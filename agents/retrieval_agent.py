"""
agents/retrieval_agent.py — Retrieval Agent

Responsibilities:
  1. Instantiate the HybridSearcher.
  2. Run hybrid search (semantic + BM25 + RRF) on the sanitized query.
  3. Optionally apply metadata filters based on query context.
  4. Populate state with retrieved_chunks and retrieval_method.

This agent is a pure function: receives state, returns updated state.
"""

from __future__ import annotations
import logging

import config
from memory.state import AgentState
from retrieval.hybrid_search import HybridSearcher

logger = logging.getLogger(__name__)

# Topic keywords to attempt metadata filtering
TOPIC_KEYWORDS: dict[str, str] = {
    "transformer": "transformers",
    "attention": "transformers",
    "bert": "transformers",
    "gpt": "transformers",
    "multi-agent": "multi-agent systems",
    "multi agent": "multi-agent systems",
    "langgraph": "multi-agent systems",
    "crewai": "multi-agent systems",
    "rag": "rag systems",
    "retrieval augmented": "rag systems",
    "vector": "rag systems",
    "chromadb": "rag systems",
    "embedding": "rag systems",
    "bm25": "rag systems",
    "evaluation": "llm evaluation",
    "deepeval": "llm evaluation",
    "ragas": "llm evaluation",
    "faithfulness": "llm evaluation",
    "hallucination": "llm evaluation",
}


def retrieval_agent(state: AgentState) -> AgentState:
    """
    LangGraph node: Retrieval Agent.

    Runs hybrid search (semantic + BM25 + RRF) and populates retrieved_chunks.

    Args:
        state: Current AgentState with sanitized_query populated.

    Returns:
        Updated AgentState with retrieved_chunks and retrieval_method.
    """
    query = state.get("sanitized_query", "")
    logger.info(f"[Retrieval] Running hybrid search for: '{query[:80]}...'")

    if not query:
        logger.warning("[Retrieval] Empty query. Returning empty chunks.")
        return {
            **state,
            "retrieved_chunks": [],
            "retrieval_method": "hybrid+rrf",
        }

    try:
        searcher = HybridSearcher(collection_name=config.CHROMA_COLLECTION_NAME)

        # Run hybrid search
        results = searcher.search(
            query=query,
            top_k=config.TOP_K_RETRIEVAL,
            alpha=config.HYBRID_ALPHA,
        )

        # Optionally apply metadata filter based on inferred topic
        inferred_topic = _infer_topic_from_query(query)
        if inferred_topic and results:
            filtered = searcher.filter_by_metadata(results, {"topic": inferred_topic})
            # Only apply filter if it doesn't reduce results to zero
            if filtered:
                results = filtered
                logger.info(f"[Retrieval] Applied topic filter '{inferred_topic}': {len(results)} docs")
            else:
                logger.info(f"[Retrieval] Topic filter '{inferred_topic}' yielded 0 results — keeping unfiltered.")

        logger.info(f"[Retrieval] Retrieved {len(results)} chunks via hybrid+rrf.")

        return {
            **state,
            "retrieved_chunks": results,
            "retrieval_method": "hybrid+rrf",
        }

    except Exception as e:
        logger.error(f"[Retrieval] Search failed: {e}")
        return {
            **state,
            "retrieved_chunks": [],
            "retrieval_method": "hybrid+rrf",
        }


def _infer_topic_from_query(query: str) -> str | None:
    """
    Attempt to infer a topic label from keywords in the query.
    Returns a topic string or None if no match found.
    """
    query_lower = query.lower()
    for keyword, topic in TOPIC_KEYWORDS.items():
        if keyword in query_lower:
            return topic
    return None
