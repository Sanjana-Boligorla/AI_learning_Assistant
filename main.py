"""
main.py — CLI Entry Point for the Smart Learning Assistant

Interactive command-line interface using rich for formatted output.
Runs the full LangGraph multi-agent pipeline and displays results.

Usage:
    python main.py
"""

from __future__ import annotations
import logging
import os
import subprocess
import sys

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text
from rich import box

# Configure logging (suppress noisy third-party loggers)
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logging.getLogger("httpx").setLevel(logging.ERROR)
logging.getLogger("chromadb").setLevel(logging.ERROR)
logging.getLogger("openai").setLevel(logging.ERROR)

import config
from retrieval.vector_store import get_collection

console = Console()


def _print_banner() -> None:
    """Display the welcome banner."""
    console.print(
        Panel(
            "[bold cyan]🎓 Smart Learning Assistant[/bold cyan]\n"
            "[dim]AI-Powered Multi-Agent Learning System[/dim]\n\n"
            "[white]Powered by: GPT-4o · LangGraph · ChromaDB · BM25 · DeepEval[/white]\n\n"
            "Type your question and press Enter.\n"
            "Type [bold red]exit[/bold red] or [bold red]quit[/bold red] to stop.\n\n"
            "[dim]Example queries:[/dim]\n"
            "  • Explain how Transformers work\n"
            "  • Summarize RAG systems\n"
            "  • Give me a quiz on LLM evaluation\n"
            "  • Create study notes on multi-agent AI",
            title="[bold]Welcome[/bold]",
            border_style="cyan",
            padding=(1, 2),
        )
    )


def _check_and_ingest() -> None:
    """Check if ChromaDB has documents; auto-ingest if not."""
    try:
        collection = get_collection()
        count = collection.count()
        if count == 0:
            console.print(
                Panel(
                    "[yellow]⚠️  ChromaDB is empty. Running document ingestion...[/yellow]",
                    border_style="yellow",
                )
            )
            subprocess.run([sys.executable, "ingest.py"], check=True)
            console.print("[green]✅ Documents ingested successfully.[/green]\n")
        else:
            console.print(f"[dim]✅ ChromaDB ready: {count} document chunks loaded.[/dim]\n")
    except Exception as e:
        console.print(f"[red]❌ Could not verify ChromaDB: {e}[/red]")


def _confidence_color(score: float) -> str:
    """Return a color name based on the confidence score."""
    if score >= 0.8:
        return "green"
    elif score >= 0.6:
        return "yellow"
    return "red"


def _print_response(result: dict) -> None:
    """Print the full agent response in a styled rich panel."""
    final_response = result.get("final_response", "No response generated.")
    confidence = result.get("confidence_score", 0.0)
    faithfulness = result.get("faithfulness_score", 0.0)
    relevance = result.get("relevance_score", 0.0)
    hallucination = result.get("hallucination_detected", False)
    sources = result.get("sources", [])
    follow_ups = result.get("follow_up_topics", [])
    correction_count = result.get("correction_count", 0)
    intent = result.get("intent", "general")
    evaluation_passed = result.get("evaluation_passed", False)

    color = _confidence_color(confidence)

    # ── Response Panel ────────────────────────────────────────────────────────
    console.print(
        Panel(
            final_response,
            title=f"[bold {color}]📚 Response  •  Intent: {intent.upper()}[/bold {color}]",
            border_style=color,
            padding=(1, 2),
        )
    )

    # ── Metrics Table ─────────────────────────────────────────────────────────
    table = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    table.add_column("Metric", style="bold dim", min_width=22)
    table.add_column("Value", min_width=20)

    def fmt_score(score: float) -> str:
        color = "green" if score >= 0.8 else "yellow" if score >= 0.6 else "red"
        return f"[{color}]{score:.3f}[/{color}]"

    table.add_row("🎯 Confidence Score", fmt_score(confidence))
    table.add_row("📖 Faithfulness", fmt_score(faithfulness))
    table.add_row("🎯 Relevance", fmt_score(relevance))
    table.add_row(
        "🔍 Hallucination",
        "[green]None detected[/green]" if not hallucination else "[red]⚠️  Detected[/red]",
    )
    table.add_row(
        "✅ Evaluation",
        "[green]Passed[/green]" if evaluation_passed else "[yellow]Marginal[/yellow]",
    )
    if correction_count > 0:
        table.add_row("🔄 Self-Corrections", f"[cyan]{correction_count}[/cyan] iteration(s)")

    if sources:
        table.add_row("📁 Sources", " | ".join(sources))

    if follow_ups:
        table.add_row("💡 Follow-up Topics", "")
        for i, topic in enumerate(follow_ups, 1):
            table.add_row(f"  {i}.", f"[dim]{topic}[/dim]")

    console.print(
        Panel(
            table,
            title="[dim]📊 Quality Metrics[/dim]",
            border_style="dim",
        )
    )


def _print_blocked(result: dict) -> None:
    """Print a warning panel when security blocks the query."""
    reason = result.get("security_reason", "Request blocked.")
    response = result.get("final_response", "")
    console.print(
        Panel(
            f"[bold red]🚫 Query Blocked[/bold red]\n\n"
            f"[red]{reason}[/red]\n\n"
            f"{response}",
            border_style="red",
        )
    )


def main() -> None:
    """Main CLI loop."""
    # Validate API key
    try:
        config.validate_config()
    except EnvironmentError as e:
        console.print(f"[bold red]❌ Configuration Error:[/bold red] {e}")
        sys.exit(1)

    # Import the compiled graph (after config is validated)
    from workflow.graph import app

    # Check/ingest documents
    _check_and_ingest()

    # Display banner
    _print_banner()

    # Initial state template
    def _initial_state(query: str) -> dict:
        return {
            "user_query": query,
            "sanitized_query": "",
            "security_passed": False,
            "security_reason": "",
            "intent": "",
            "workflow_type": "",
            "retrieved_chunks": [],
            "retrieval_method": "",
            "generated_response": "",
            "generation_prompt": "",
            "faithfulness_score": 0.0,
            "relevance_score": 0.0,
            "hallucination_detected": False,
            "overall_quality_score": 0.0,
            "reviewer_feedback": "",
            "correction_count": 0,
            "correction_needed": False,
            "deepeval_scores": {},
            "evaluation_passed": False,
            "final_response": "",
            "confidence_score": 0.0,
            "sources": [],
            "follow_up_topics": [],
            "messages": [],
        }

    # ── Interactive Loop ──────────────────────────────────────────────────────
    while True:
        try:
            user_input = Prompt.ask("\n[bold cyan]❓ Your Query[/bold cyan]")

            if user_input.strip().lower() in {"exit", "quit", "q", ":q"}:
                console.print(
                    Panel(
                        "[bold]Thanks for learning with the Smart Assistant! 👋[/bold]",
                        border_style="cyan",
                    )
                )
                break

            if not user_input.strip():
                console.print("[yellow]Please enter a query.[/yellow]")
                continue

            # Show processing indicator
            console.print("[dim]⚙️  Processing through multi-agent pipeline...[/dim]")

            # Run the graph
            initial_state = _initial_state(user_input.strip())
            result = app.invoke(initial_state)

            # Display results
            if result.get("security_passed", False):
                _print_response(result)
            else:
                _print_blocked(result)

        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted. Type 'exit' to quit.[/yellow]")
            continue
        except Exception as e:
            console.print(f"[red]❌ Error:[/red] {e}")
            logging.exception("Unhandled error in main loop")


if __name__ == "__main__":
    main()
