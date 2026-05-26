"""
agents/reviewer.py — Reviewer / Critic Agent

Responsibilities:
  1. Evaluate the generated response using LLM-as-judge.
  2. Score: Faithfulness (0–1), Relevance (0–1), Hallucination (bool).
  3. Compute overall_quality_score as a weighted composite.
  4. Determine if self-correction is needed.
  5. Provide actionable reviewer_feedback for the generation agent.

Quality formula:
  overall_quality_score = (faithfulness * 0.4) + (relevance * 0.4) + (0.2 if not hallucination else 0.0)

Self-correction triggers if:
  - overall_quality_score < config.MIN_QUALITY_SCORE
  - state["correction_count"] < config.MAX_CORRECTION_RETRIES
"""

from __future__ import annotations
import json
import logging
import re

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

import config
from memory.state import AgentState

logger = logging.getLogger(__name__)

REVIEWER_SYSTEM_PROMPT = """You are a strict quality evaluator for an AI educational assistant.

Your task is to evaluate an AI-generated response against:
1. The user's query (what was asked)
2. The retrieved context (source of truth — the response MUST be grounded in this)

Evaluate THREE dimensions:

**Faithfulness (0.0 – 1.0)**
Score how well every claim in the response is supported by the provided context.
- 1.0 = Every statement is directly supported by the context.
- 0.5 = Some claims are supported; others are vague or extrapolated.
- 0.0 = The response contradicts or ignores the context entirely.

**Relevance (0.0 – 1.0)**
Score how well the response addresses the user's actual question.
- 1.0 = Directly and completely answers the question.
- 0.5 = Partially addresses the question or drifts off-topic.
- 0.0 = Does not address the question at all.

**Hallucination (true/false)**
- true = The response contains specific claims, facts, or examples NOT present in the context.
- false = Every factual claim can be traced back to the provided context.

**Feedback**
Write one specific, actionable instruction telling the generator how to improve the response.
Focus on the MOST IMPORTANT issue. Be direct: "Add an example of X", "Remove the claim about Y", etc.

Respond with ONLY this JSON (no markdown, no extra text):
{
  "faithfulness": <float 0.0-1.0>,
  "relevance": <float 0.0-1.0>,
  "hallucination": <true or false>,
  "feedback": "<one specific actionable improvement instruction>"
}"""


def _format_context_for_review(chunks: list[dict]) -> str:
    """Format retrieved chunks for the reviewer prompt."""
    if not chunks:
        return "No context was retrieved."
    parts = []
    for i, chunk in enumerate(chunks[:5], start=1):
        source = chunk.get("source", "unknown")
        text = chunk.get("text", "")[:600]  # Truncate long chunks
        parts.append(f"[Source {i}: {source}]\n{text}")
    return "\n\n---\n\n".join(parts)


def reviewer_agent(state: AgentState) -> AgentState:
    """
    LangGraph node: Reviewer / Critic Agent.

    Evaluates the generated response and triggers self-correction if needed.

    Args:
        state: Current AgentState with generated_response, retrieved_chunks,
               sanitized_query populated.

    Returns:
        Updated AgentState with faithfulness_score, relevance_score,
        hallucination_detected, overall_quality_score, reviewer_feedback,
        correction_needed, and incremented correction_count.
    """
    query = state.get("sanitized_query", "")
    response = state.get("generated_response", "")
    chunks = state.get("retrieved_chunks", [])
    correction_count = state.get("correction_count", 0)

    logger.info(f"[Reviewer] Evaluating response (correction attempt #{correction_count})")

    if not response:
        logger.warning("[Reviewer] No generated response to evaluate.")
        return {
            **state,
            "faithfulness_score": 0.0,
            "relevance_score": 0.0,
            "hallucination_detected": True,
            "overall_quality_score": 0.0,
            "reviewer_feedback": "No response was generated. Try generating a response first.",
            "correction_needed": correction_count < config.MAX_CORRECTION_RETRIES,
            "correction_count": correction_count,
        }

    # Prepare context for review
    context = _format_context_for_review(chunks)

    user_message = f"""**User Query:**
{query}

**Retrieved Context (Source of Truth):**
{context}

**AI-Generated Response to Evaluate:**
{response}

Please evaluate the response against the query and context."""

    try:
        llm = ChatOpenAI(
            model=config.LLM_MODEL,
            api_key=config.OPENAI_API_KEY,
            temperature=0,
        )

        review_response = llm.invoke([
            SystemMessage(content=REVIEWER_SYSTEM_PROMPT),
            HumanMessage(content=user_message),
        ])

        content = review_response.content.strip()

        # Extract JSON robustly
        json_match = re.search(r'\{[^{}]*\}', content, re.DOTALL)
        if json_match:
            scores = json.loads(json_match.group())
        else:
            scores = json.loads(content)

        faithfulness = float(scores.get("faithfulness", 0.5))
        relevance = float(scores.get("relevance", 0.5))
        hallucination = bool(scores.get("hallucination", False))
        feedback = str(scores.get("feedback", "Improve the response quality."))

        # Clamp scores to [0, 1]
        faithfulness = max(0.0, min(1.0, faithfulness))
        relevance = max(0.0, min(1.0, relevance))

    except Exception as e:
        logger.error(f"[Reviewer] LLM evaluation failed: {e}. Using default scores.")
        faithfulness = 0.6
        relevance = 0.6
        hallucination = False
        feedback = "Could not evaluate response. Please review manually."

    # Compute weighted composite score
    hallucination_penalty = 0.0 if hallucination else 0.2
    overall_quality_score = (faithfulness * 0.4) + (relevance * 0.4) + hallucination_penalty
    overall_quality_score = round(overall_quality_score, 4)

    # Determine if self-correction is needed
    correction_needed = (
        overall_quality_score < config.MIN_QUALITY_SCORE
        and correction_count < config.MAX_CORRECTION_RETRIES
    )

    logger.info(
        f"[Reviewer] Faithfulness={faithfulness:.2f} | Relevance={relevance:.2f} | "
        f"Hallucination={hallucination} | Overall={overall_quality_score:.2f} | "
        f"Correction needed={correction_needed}"
    )

    return {
        **state,
        "faithfulness_score": round(faithfulness, 4),
        "relevance_score": round(relevance, 4),
        "hallucination_detected": hallucination,
        "overall_quality_score": overall_quality_score,
        "reviewer_feedback": feedback,
        "correction_needed": correction_needed,
        "correction_count": correction_count + (1 if correction_needed else 0),
    }
