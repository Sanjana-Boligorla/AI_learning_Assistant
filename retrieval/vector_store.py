"""
retrieval/vector_store.py — ChromaDB Vector Store Setup

Handles document ingestion, embedding, and semantic search using:
- ChromaDB PersistentClient for local vector storage
- OpenAI text-embedding-3-small for generating embeddings
- LangChain OpenAIEmbeddings for embedding abstraction

Exposes: get_collection(), ingest_documents(), semantic_search()
"""

from __future__ import annotations
import logging
from typing import Any

import chromadb
from chromadb.config import Settings
from langchain_openai import OpenAIEmbeddings

import config

logger = logging.getLogger(__name__)

# ── Singleton pattern for ChromaDB client ─────────────────────────────────────
_client: chromadb.PersistentClient | None = None
_embeddings: OpenAIEmbeddings | None = None


def _get_client() -> chromadb.PersistentClient:
    """Return (or create) the singleton ChromaDB PersistentClient."""
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)
        logger.info(f"[VectorStore] ChromaDB client initialised at: {config.CHROMA_PERSIST_DIR}")
    return _client


def _get_embeddings() -> OpenAIEmbeddings:
    """Return (or create) the singleton OpenAI Embeddings model."""
    global _embeddings
    if _embeddings is None:
        _embeddings = OpenAIEmbeddings(
            model=config.EMBEDDING_MODEL,
            api_key=config.OPENAI_API_KEY,
        )
        logger.info(f"[VectorStore] Embeddings model loaded: {config.EMBEDDING_MODEL}")
    return _embeddings


def get_collection() -> chromadb.Collection:
    """
    Returns the ChromaDB collection for the learning assistant.
    Creates the collection if it does not exist.
    """
    client = _get_client()
    collection = client.get_or_create_collection(
        name=config.CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # Use cosine similarity
    )
    logger.debug(f"[VectorStore] Collection '{config.CHROMA_COLLECTION_NAME}' has {collection.count()} docs")
    return collection


def ingest_documents(docs: list[dict]) -> None:
    """
    Embed and store a list of documents into ChromaDB.

    Args:
        docs: List of dicts with keys:
            - text (str): The document text content
            - source (str): Source filename/identifier
            - metadata (dict, optional): Additional metadata (topic, difficulty, tags)

    Each stored document will have metadata: source, topic, difficulty, tags
    """
    if not docs:
        logger.warning("[VectorStore] ingest_documents called with empty list.")
        return

    embeddings_model = _get_embeddings()
    collection = get_collection()

    texts: list[str] = []
    metadatas: list[dict] = []
    ids: list[str] = []

    for i, doc in enumerate(docs):
        text = doc.get("text", "").strip()
        if not text:
            continue

        source = doc.get("source", f"doc_{i}")
        meta = doc.get("metadata", {})

        # Build rich metadata
        metadata = {
            "source": source,
            "topic": meta.get("topic", _infer_topic(source)),
            "difficulty": meta.get("difficulty", "intermediate"),
            "tags": meta.get("tags", ""),
        }

        # Generate a stable unique ID
        doc_id = f"{source}_chunk_{i}"

        texts.append(text)
        metadatas.append(metadata)
        ids.append(doc_id)

    if not texts:
        logger.warning("[VectorStore] No valid texts found in documents list.")
        return

    # Generate embeddings in batch
    logger.info(f"[VectorStore] Embedding {len(texts)} document chunks...")
    try:
        vectors = embeddings_model.embed_documents(texts)
    except Exception as e:
        logger.error(f"[VectorStore] Embedding failed: {e}")
        raise

    # Upsert into ChromaDB (avoids duplicates on re-ingest)
    collection.upsert(
        embeddings=vectors,
        documents=texts,
        metadatas=metadatas,
        ids=ids,
    )
    logger.info(f"[VectorStore] Successfully ingested {len(texts)} chunks into ChromaDB.")


def semantic_search(query: str, top_k: int = 5) -> list[dict]:
    """
    Perform semantic (vector similarity) search for the given query.

    Args:
        query: The search query string
        top_k: Number of top results to return

    Returns:
        List of dicts: [{text, source, score, metadata}]
    """
    try:
        embeddings_model = _get_embeddings()
        collection = get_collection()

        if collection.count() == 0:
            logger.warning("[VectorStore] Collection is empty. Run ingest.py first.")
            return []

        # Embed the query
        query_vector = embeddings_model.embed_query(query)

        # Query ChromaDB
        results = collection.query(
            query_embeddings=[query_vector],
            n_results=min(top_k, collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        # Parse results
        output: list[dict] = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for doc, meta, dist in zip(docs, metas, distances):
            # ChromaDB cosine distance: 0=identical, 2=opposite → convert to similarity score
            similarity = 1.0 - (dist / 2.0)
            output.append({
                "text": doc,
                "source": meta.get("source", "unknown"),
                "score": round(similarity, 4),
                "metadata": meta,
            })

        logger.info(f"[VectorStore] Semantic search returned {len(output)} results.")
        return output

    except Exception as e:
        logger.error(f"[VectorStore] Semantic search failed: {e}")
        return []


def get_all_documents() -> list[dict]:
    """
    Retrieve all documents from ChromaDB.
    Used by BM25 to build its index.

    Returns:
        List of dicts: [{text, source, metadata}]
    """
    try:
        collection = get_collection()
        count = collection.count()
        if count == 0:
            return []

        results = collection.get(
            limit=count,
            include=["documents", "metadatas"],
        )

        output: list[dict] = []
        docs = results.get("documents", [])
        metas = results.get("metadatas", [])

        for doc, meta in zip(docs, metas):
            output.append({
                "text": doc,
                "source": meta.get("source", "unknown"),
                "metadata": meta,
            })

        return output

    except Exception as e:
        logger.error(f"[VectorStore] get_all_documents failed: {e}")
        return []


def _infer_topic(source: str) -> str:
    """Infer a topic label from the source filename."""
    source_lower = source.lower()
    if "transformer" in source_lower:
        return "transformers"
    elif "multi_agent" in source_lower or "multiagent" in source_lower:
        return "multi-agent systems"
    elif "rag" in source_lower or "retrieval" in source_lower:
        return "rag systems"
    elif "eval" in source_lower:
        return "llm evaluation"
    return "general"
