"""
evaluation/deepeval_metrics.py — DeepEval Evaluation Metrics

Runs DeepEval's Answer Relevancy, Faithfulness, and Hallucination metrics
against the generated response and retrieved context.

Uses LLMTestCase to package: input query, actual output, and retrieval context.
Returns a structured dict of scores and a pass/fail verdict.
"""

from __future__ import annotations
import logging
from typing import Optional

import config
from memory.state import AgentState

logger = logging.getLogger(__name__)

# Score threshold: a metric must score >= this to "pass"
METRIC_THRESHOLD: float = 0.6


def run_deepeval(state: AgentState) -> dict:
    """
    Run DeepEval metrics on the generated response.

    Metrics used:
    - AnswerRelevancyMetric: Does the answer address the question?
    - FaithfulnessMetric: Is the answer grounded in the retrieved context?
    - HallucinationMetric: Did the model fabricate facts?

    Args:
        state: AgentState with sanitized_query, generated_response, retrieved_chunks.

    Returns:
        Dict with keys: answer_relevancy, faithfulness, hallucination, passed.
    """
    query = state.get("sanitized_query", "")
    response = state.get("generated_response", "")
    chunks = state.get("retrieved_chunks", [])

    if not response:
        logger.warning("[DeepEval] No response to evaluate.")
        return _default_scores(passed=False)

    # Extract text from retrieved chunks for retrieval context
    retrieval_context: list[str] = [
        chunk.get("text", "") for chunk in chunks if chunk.get("text")
    ]

    if not retrieval_context:
        logger.warning("[DeepEval] No retrieval context available. Skipping hallucination metric.")

    try:
        from deepeval import evaluate
        from deepeval.metrics import (
            AnswerRelevancyMetric,
            FaithfulnessMetric,
            HallucinationMetric,
        )
        from deepeval.test_case import LLMTestCase

        # Build the test case
        test_case = LLMTestCase(
            input=query,
            actual_output=response,
            retrieval_context=retrieval_context if retrieval_context else ["No context available."],
        )

        # Instantiate metrics
        metrics = [
            AnswerRelevancyMetric(threshold=METRIC_THRESHOLD, model="gpt-4o", verbose_mode=False),
            FaithfulnessMetric(threshold=METRIC_THRESHOLD, model="gpt-4o", verbose_mode=False),
            HallucinationMetric(threshold=METRIC_THRESHOLD, model="gpt-4o", verbose_mode=False),
        ]

        # Run evaluation
        logger.info("[DeepEval] Running evaluation metrics...")
        evaluate(test_cases=[test_case], metrics=metrics, print_results=False)

        # Extract scores
        answer_relevancy = _extract_score(metrics[0])
        faithfulness = _extract_score(metrics[1])
        hallucination = _extract_score(metrics[2])

        all_passed = all([
            answer_relevancy >= METRIC_THRESHOLD,
            faithfulness >= METRIC_THRESHOLD,
            hallucination >= METRIC_THRESHOLD,
        ])

        scores = {
            "answer_relevancy": round(answer_relevancy, 4),
            "faithfulness": round(faithfulness, 4),
            "hallucination": round(hallucination, 4),
            "passed": all_passed,
        }
        logger.info(f"[DeepEval] Scores: {scores}")
        return scores

    except ImportError:
        logger.warning("[DeepEval] deepeval not installed. Using fallback scores from reviewer.")
        return _fallback_from_state(state)

    except Exception as e:
        logger.error(f"[DeepEval] Evaluation failed: {e}. Using fallback scores.")
        return _fallback_from_state(state)


def _extract_score(metric) -> float:
    """Safely extract the score from a DeepEval metric object."""
    try:
        score = getattr(metric, "score", None)
        if score is None:
            # Some DeepEval versions use .score_metadata
            score = getattr(metric, "score_metadata", {}).get("score", 0.5)
        return float(score) if score is not None else 0.5
    except Exception:
        return 0.5


def _fallback_from_state(state: AgentState) -> dict:
    """
    Use reviewer agent scores as fallback when DeepEval is unavailable.
    Normalizes them to the same dict format.
    """
    faithfulness = state.get("faithfulness_score", 0.5)
    relevance = state.get("relevance_score", 0.5)
    hallucination = state.get("hallucination_detected", False)

    # Map hallucination bool to a score (1.0 = no hallucination = good)
    hallucination_score = 0.0 if hallucination else 1.0

    passed = (
        faithfulness >= METRIC_THRESHOLD
        and relevance >= METRIC_THRESHOLD
        and hallucination_score >= METRIC_THRESHOLD
    )

    return {
        "answer_relevancy": round(relevance, 4),
        "faithfulness": round(faithfulness, 4),
        "hallucination": round(hallucination_score, 4),
        "passed": passed,
    }


def _default_scores(passed: bool = False) -> dict:
    """Return zero scores as a safe default."""
    return {
        "answer_relevancy": 0.0,
        "faithfulness": 0.0,
        "hallucination": 0.0,
        "passed": passed,
    }
