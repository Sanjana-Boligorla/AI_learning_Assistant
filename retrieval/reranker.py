"""
retrieval/reranker.py — Reciprocal Rank Fusion (RRF) Re-Ranking

Implements the RRF algorithm to merge ranked result lists from multiple
retrieval methods (e.g., semantic search + BM25 keyword search) into a
single unified ranking without requiring score normalization.

RRF Formula: RRF_score(doc) = Σ  1 / (k + rank_i)
where k=60 (smoothing constant) and rank_i is the document's rank in list i.
"""

from __future__ import annotations
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)

# RRF smoothing constant — original paper uses k=60
RRF_K: int = 60


def reciprocal_rank_fusion(
    result_lists: list[list[dict]],
    top_k: int = 5,
) -> list[dict]:
    """
    Merge multiple ranked result lists using Reciprocal Rank Fusion (RRF).

    Args:
        result_lists: A list of ranked result lists. Each list contains dicts
                      with keys: {text, source, score, metadata}.
                      Documents at index 0 are rank 1 (highest rank).
        top_k: Number of top documents to return after fusion.

    Returns:
        A list of top_k documents sorted by descending RRF score.
        Each dict has: {text, source, score, metadata, rrf_score}
    """
    if not result_lists:
        logger.warning("[RRF] No result lists provided to fusion.")
        return []

    # Track RRF scores and document content by a unique key
    rrf_scores: dict[str, float] = defaultdict(float)
    doc_store: dict[str, dict] = {}  # key → full document dict

    for ranked_list in result_lists:
        for rank, doc in enumerate(ranked_list, start=1):
            # Use (source + first 100 chars of text) as a stable doc key
            doc_key = _make_doc_key(doc)

            # Accumulate RRF score
            rrf_scores[doc_key] += 1.0 / (RRF_K + rank)

            # Store document (first occurrence wins for content)
            if doc_key not in doc_store:
                doc_store[doc_key] = doc.copy()

    if not rrf_scores:
        logger.warning("[RRF] No documents to rank.")
        return []

    # Sort by descending RRF score
    sorted_keys = sorted(rrf_scores, key=lambda k: rrf_scores[k], reverse=True)

    # Build output list
    results: list[dict] = []
    for key in sorted_keys[:top_k]:
        doc = doc_store[key].copy()
        doc["rrf_score"] = round(rrf_scores[key], 6)
        doc["score"] = doc["rrf_score"]  # Override score with RRF score
        results.append(doc)

    logger.info(
        f"[RRF] Fused {sum(len(r) for r in result_lists)} docs from "
        f"{len(result_lists)} lists → top {len(results)} results."
    )
    return results


def _make_doc_key(doc: dict) -> str:
    """
    Generate a stable string key for a document to identify duplicates
    across different retrieval result lists.
    """
    source = doc.get("source", "")
    text = doc.get("text", "")
    # Use source + first 120 characters of text as the key
    return f"{source}::{text[:120]}"
