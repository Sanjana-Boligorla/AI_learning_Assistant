"""
retrieval/hybrid_search.py — Hybrid Semantic + BM25 Search with RRF Fusion

Combines dense vector (semantic) search via ChromaDB with sparse keyword
search via BM25 (rank_bm25.BM25Okapi). Results are fused using Reciprocal
Rank Fusion (RRF) for best-of-both-worlds retrieval quality.

Usage:
    searcher = HybridSearcher(collection_name="learning_assistant")
    results = searcher.search("Explain attention mechanism", top_k=5)
"""

from __future__ import annotations
import logging
from typing import Optional

from rank_bm25 import BM25Okapi

import config
from retrieval.vector_store import semantic_search, get_all_documents
from retrieval.reranker import reciprocal_rank_fusion

logger = logging.getLogger(__name__)


class HybridSearcher:
    """
    Hybrid search combining semantic (ChromaDB) and keyword (BM25) retrieval,
    fused with Reciprocal Rank Fusion (RRF).

    Args:
        collection_name: ChromaDB collection to query (informational only;
                         vector_store module handles actual collection access).
    """

    def __init__(self, collection_name: str = config.CHROMA_COLLECTION_NAME):
        self.collection_name = collection_name
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_docs: list[dict] = []
        self._build_bm25_index()

    # ── BM25 Index ──────────────────────────────────────────────────────────

    def _build_bm25_index(self) -> None:
        """Load all documents from ChromaDB and build the BM25 index."""
        try:
            self._bm25_docs = get_all_documents()
            if not self._bm25_docs:
                logger.warning("[HybridSearch] No documents found in ChromaDB. BM25 index is empty.")
                self._bm25 = None
                return

            # Tokenize: lowercase word-split (simple but effective for BM25)
            tokenized_corpus = [
                _tokenize(doc["text"]) for doc in self._bm25_docs
            ]
            self._bm25 = BM25Okapi(tokenized_corpus)
            logger.info(f"[HybridSearch] BM25 index built with {len(self._bm25_docs)} documents.")
        except Exception as e:
            logger.error(f"[HybridSearch] Failed to build BM25 index: {e}")
            self._bm25 = None

    def rebuild_index(self) -> None:
        """Re-build the BM25 index (call after new documents are ingested)."""
        logger.info("[HybridSearch] Rebuilding BM25 index...")
        self._build_bm25_index()

    # ── BM25 Search ─────────────────────────────────────────────────────────

    def bm25_search(self, query: str, top_k: int = 10) -> list[dict]:
        """
        Perform BM25 keyword search over the stored document corpus.

        Args:
            query: Search query string
            top_k: Number of top results to return

        Returns:
            List of dicts: [{text, source, score, metadata}] sorted by BM25 score desc.
        """
        if self._bm25 is None or not self._bm25_docs:
            logger.warning("[HybridSearch] BM25 index not available, skipping keyword search.")
            return []

        try:
            tokenized_query = _tokenize(query)
            scores = self._bm25.get_scores(tokenized_query)

            # Create (score, doc_index) pairs and sort descending
            scored = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
            top_indices = [idx for idx, score in scored[:top_k] if score > 0]

            results: list[dict] = []
            for idx in top_indices:
                doc = self._bm25_docs[idx]
                results.append({
                    "text": doc["text"],
                    "source": doc.get("source", "unknown"),
                    "score": round(float(scores[idx]), 4),
                    "metadata": doc.get("metadata", {}),
                })

            logger.info(f"[HybridSearch] BM25 returned {len(results)} results.")
            return results

        except Exception as e:
            logger.error(f"[HybridSearch] BM25 search failed: {e}")
            return []

    # ── Semantic Search ──────────────────────────────────────────────────────

    def semantic_search(self, query: str, top_k: int = 10) -> list[dict]:
        """
        Perform semantic vector similarity search via ChromaDB.

        Args:
            query: Search query string
            top_k: Number of top results to return

        Returns:
            List of dicts: [{text, source, score, metadata}]
        """
        return semantic_search(query, top_k=top_k)

    # ── Hybrid Search (Main Entry Point) ─────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = config.TOP_K_RETRIEVAL,
        alpha: float = config.HYBRID_ALPHA,
    ) -> list[dict]:
        """
        Run hybrid search: semantic + BM25, fused with RRF.

        Args:
            query: The user's search query
            top_k: Number of final results to return after fusion
            alpha: Blend weight — 0.0 = pure BM25, 1.0 = pure semantic, 0.5 = balanced.
                   Controls which retrieval lists are fed to RRF (or used exclusively).

        Returns:
            Fused and ranked list of top_k documents.
        """
        logger.info(f"[HybridSearch] Searching: '{query}' | top_k={top_k} | alpha={alpha}")

        result_lists: list[list[dict]] = []

        # Always fetch more candidates than top_k for better fusion
        fetch_k = max(top_k * 2, 10)

        if alpha < 1.0:
            # Include BM25 results
            bm25_results = self.bm25_search(query, top_k=fetch_k)
            if bm25_results:
                result_lists.append(bm25_results)
                logger.info(f"[HybridSearch] BM25 candidates: {len(bm25_results)}")

        if alpha > 0.0:
            # Include semantic results
            semantic_results = self.semantic_search(query, top_k=fetch_k)
            if semantic_results:
                result_lists.append(semantic_results)
                logger.info(f"[HybridSearch] Semantic candidates: {len(semantic_results)}")

        if not result_lists:
            logger.warning("[HybridSearch] Both search methods returned empty results.")
            return []

        # If only one method has results, return directly
        if len(result_lists) == 1:
            return result_lists[0][:top_k]

        # Fuse results using RRF
        fused = reciprocal_rank_fusion(result_lists, top_k=top_k)
        logger.info(f"[HybridSearch] RRF fusion complete: {len(fused)} final results.")
        return fused

    # ── Metadata Filtering ───────────────────────────────────────────────────

    def filter_by_metadata(
        self,
        results: list[dict],
        filters: dict,
    ) -> list[dict]:
        """
        Filter retrieved results by metadata fields.

        Args:
            results: List of result dicts from search()
            filters: Dict of {field_name: value} to filter by.
                     Supported fields: topic, difficulty, tags, source.
                     All filters are applied with AND logic.

        Returns:
            Filtered list of results (preserving original ranking order).

        Example:
            filter_by_metadata(results, {"difficulty": "advanced", "topic": "transformers"})
        """
        if not filters:
            return results

        filtered: list[dict] = []
        for result in results:
            meta = result.get("metadata", {})
            match = all(
                str(meta.get(key, "")).lower() == str(val).lower()
                for key, val in filters.items()
            )
            if match:
                filtered.append(result)

        logger.info(f"[HybridSearch] Metadata filter applied: {len(results)} → {len(filtered)} results.")
        return filtered


# ── Helpers ──────────────────────────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    """Simple lowercase word tokenizer for BM25."""
    return text.lower().split()
