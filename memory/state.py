"""
memory/state.py — Shared LangGraph state schema.

All agents read from and write to this TypedDict.
LangGraph merges state updates between nodes automatically.
"""

from __future__ import annotations
from typing import TypedDict, Annotated, Sequence, Optional
from langchain_core.messages import BaseMessage
import operator


class AgentState(TypedDict):
    """
    Shared state object passed through every node in the LangGraph workflow.
    """

    # ── Input ──────────────────────────────────────────────────────────────
    user_query: str                          # Raw user input
    sanitized_query: str                     # After security layer cleaning

    # ── Security ───────────────────────────────────────────────────────────
    security_passed: bool                    # Did the query pass security checks?
    security_reason: str                     # Why it was blocked (if failed)

    # ── Supervisor ─────────────────────────────────────────────────────────
    intent: str                              # Detected intent: explain|quiz|summarize|notes
    workflow_type: str                       # sequential|reflection

    # ── Retrieval ──────────────────────────────────────────────────────────
    retrieved_chunks: list[dict]             # List of {text, source, score, metadata}
    retrieval_method: str                    # hybrid|semantic|bm25

    # ── Generation ─────────────────────────────────────────────────────────
    generated_response: str                  # Raw LLM output
    generation_prompt: str                   # Prompt used for generation

    # ── Reviewer ───────────────────────────────────────────────────────────
    faithfulness_score: float                # 0–1: grounded in retrieved context?
    relevance_score: float                   # 0–1: does it answer the query?
    hallucination_detected: bool             # Did the model invent facts?
    overall_quality_score: float             # Weighted composite score
    reviewer_feedback: str                   # Actionable feedback for correction

    # ── Self-Correction Loop ───────────────────────────────────────────────
    correction_count: int                    # How many correction attempts so far
    correction_needed: bool                  # Should we loop back to generation?

    # ── Evaluation Framework ───────────────────────────────────────────────
    deepeval_scores: dict                    # Raw DeepEval metric results
    evaluation_passed: bool                  # Pass/fail threshold decision

    # ── Final Response ─────────────────────────────────────────────────────
    final_response: str                      # Cleaned, validated response
    confidence_score: float                  # Overall confidence (0–1)
    sources: list[str]                       # Source references
    follow_up_topics: list[str]              # Suggested next topics

    # ── Conversation History ────────────────────────────────────────────────
    messages: Annotated[Sequence[BaseMessage], operator.add]  # Running chat history
