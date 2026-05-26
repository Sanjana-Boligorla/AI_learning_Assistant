"""
evaluation/logger.py — Interaction Logger

Logs each query-response interaction to a JSONL file for analytics and debugging.
Also pretty-prints a summary to the console using rich.

Output: ./logs/interactions.jsonl (one JSON object per line)

Each log entry captures:
- Timestamps, query metadata, retrieval info
- Quality scores (faithfulness, relevance, hallucination, overall)
- DeepEval scores
- Correction count, evaluation pass/fail
- Response length
"""

from __future__ import annotations
import json
import logging
import os
from datetime import datetime

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

import config
from memory.state import AgentState

logger = logging.getLogger(__name__)
console = Console()


def log_interaction(state: AgentState) -> None:
    """
    Log a completed interaction to JSONL and pretty-print a summary to console.

    Args:
        state: Fully populated AgentState after all agents have run.
    """
    # ── Build log entry ──────────────────────────────────────────────────────
    entry = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "query": state.get("user_query", ""),
        "sanitized_query": state.get("sanitized_query", ""),
        "intent": state.get("intent", "unknown"),
        "workflow_type": state.get("workflow_type", "unknown"),
        "retrieval_method": state.get("retrieval_method", "unknown"),
        "num_chunks_retrieved": len(state.get("retrieved_chunks", [])),
        "faithfulness_score": state.get("faithfulness_score", 0.0),
        "relevance_score": state.get("relevance_score", 0.0),
        "hallucination_detected": state.get("hallucination_detected", False),
        "overall_quality_score": state.get("overall_quality_score", 0.0),
        "deepeval_scores": state.get("deepeval_scores", {}),
        "correction_count": state.get("correction_count", 0),
        "evaluation_passed": state.get("evaluation_passed", False),
        "confidence_score": state.get("confidence_score", 0.0),
        "security_passed": state.get("security_passed", True),
        "response_length": len(state.get("final_response", "")),
        "sources": state.get("sources", []),
        "follow_up_topics": state.get("follow_up_topics", []),
    }

    # ── Write to JSONL ───────────────────────────────────────────────────────
    _write_to_jsonl(entry)

    # ── Console summary (rich) ───────────────────────────────────────────────
    _print_summary(entry, state)


def _write_to_jsonl(entry: dict) -> None:
    """Append a JSON entry to the interactions log file."""
    try:
        log_dir = config.LOG_DIR
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "interactions.jsonl")

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        logger.info(f"[Logger] Interaction logged to {log_path}")

    except Exception as e:
        logger.error(f"[Logger] Failed to write log entry: {e}")


def _print_summary(entry: dict, state: AgentState) -> None:
    """Print a rich-formatted evaluation summary to the console."""
    try:
        # Build metrics table
        table = Table(box=box.SIMPLE, show_header=True, header_style="bold cyan")
        table.add_column("Metric", style="bold", min_width=20)
        table.add_column("Score", justify="right", min_width=10)
        table.add_column("Status", min_width=10)

        def score_status(score: float, threshold: float = 0.6) -> str:
            return "✅ Pass" if score >= threshold else "❌ Fail"

        def score_color(score: float) -> str:
            if score >= 0.8:
                return f"[green]{score:.3f}[/green]"
            elif score >= 0.6:
                return f"[yellow]{score:.3f}[/yellow]"
            else:
                return f"[red]{score:.3f}[/red]"

        faithfulness = entry.get("faithfulness_score", 0.0)
        relevance = entry.get("relevance_score", 0.0)
        overall = entry.get("overall_quality_score", 0.0)
        confidence = entry.get("confidence_score", 0.0)
        hallucination = entry.get("hallucination_detected", False)

        table.add_row(
            "Faithfulness", score_color(faithfulness), score_status(faithfulness)
        )
        table.add_row(
            "Relevance", score_color(relevance), score_status(relevance)
        )
        table.add_row(
            "Overall Quality", score_color(overall), score_status(overall)
        )
        table.add_row(
            "Confidence", score_color(confidence), score_status(confidence)
        )
        table.add_row(
            "Hallucination",
            "[green]None[/green]" if not hallucination else "[red]Detected[/red]",
            "[green]✅ Clean[/green]" if not hallucination else "[red]❌ Flag[/red]",
        )

        # DeepEval scores
        deepeval = entry.get("deepeval_scores", {})
        if deepeval:
            table.add_row("", "", "")
            table.add_row("[dim]DeepEval Relevancy[/dim]", score_color(deepeval.get("answer_relevancy", 0.0)), "")
            table.add_row("[dim]DeepEval Faithfulness[/dim]", score_color(deepeval.get("faithfulness", 0.0)), "")

        console.print(
            Panel(
                table,
                title=f"[bold cyan]📊 Evaluation Summary | Intent: {entry.get('intent', 'unknown').upper()}[/bold cyan]",
                subtitle=f"Corrections: {entry.get('correction_count', 0)} | "
                         f"Sources: {len(entry.get('sources', []))} | "
                         f"Response: {entry.get('response_length', 0)} chars",
                border_style="cyan",
            )
        )

    except Exception as e:
        logger.error(f"[Logger] Failed to print rich summary: {e}")
