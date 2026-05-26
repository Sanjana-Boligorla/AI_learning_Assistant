"""
ingest.py — Document Ingestion Script

Loads all .txt and .pdf files from the ./data/ folder, chunks them,
and ingests them into ChromaDB via the vector store module.

Usage:
    python ingest.py

Chunking strategy:
    - Fixed-size sliding window: ~500 characters per chunk
    - 50-character overlap to preserve context across chunk boundaries
"""

from __future__ import annotations
import os
import sys
import logging

from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich import box

import config
from retrieval.vector_store import ingest_documents, get_collection

# Configure basic logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
console = Console()

# ── Chunking Parameters ────────────────────────────────────────────────────────
CHUNK_SIZE: int = 500       # characters per chunk
CHUNK_OVERLAP: int = 50     # overlap between consecutive chunks
DATA_DIR: str = "./data"


def _chunk_text(text: str, source: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """
    Split text into overlapping fixed-size chunks.

    Args:
        text: Full document text
        source: Source filename for metadata
        chunk_size: Max characters per chunk
        overlap: Number of overlapping characters between chunks

    Returns:
        List of chunk dicts: {text, source, metadata}
    """
    chunks: list[dict] = []
    start = 0
    total_len = len(text)
    chunk_index = 0

    # Infer topic from filename
    topic = _infer_topic(source)

    while start < total_len:
        end = min(start + chunk_size, total_len)
        chunk_text = text[start:end].strip()

        if len(chunk_text) > 50:  # Skip very short trailing chunks
            chunks.append({
                "text": chunk_text,
                "source": source,
                "metadata": {
                    "topic": topic,
                    "difficulty": "intermediate",
                    "tags": _generate_tags(topic),
                    "chunk_index": chunk_index,
                },
            })
            chunk_index += 1

        if end == total_len:
            break
        # Move start forward by (chunk_size - overlap) for sliding window
        start += chunk_size - overlap

    return chunks


def _infer_topic(filename: str) -> str:
    """Infer a topic label from the filename."""
    name = filename.lower().replace(".txt", "").replace(".pdf", "")
    if "transformer" in name:
        return "transformers"
    elif "multi_agent" in name or "multiagent" in name:
        return "multi-agent systems"
    elif "rag" in name or "retrieval" in name:
        return "rag systems"
    elif "eval" in name:
        return "llm evaluation"
    return "general"


def _generate_tags(topic: str) -> str:
    """Generate relevant tags for a topic."""
    tag_map = {
        "transformers": "attention,bert,gpt,neural network,nlp",
        "multi-agent systems": "langgraph,agents,orchestration,crewai,supervisor",
        "rag systems": "retrieval,embeddings,chromadb,bm25,hybrid search",
        "llm evaluation": "deepeval,ragas,faithfulness,hallucination,metrics",
        "general": "ai,machine learning",
    }
    return tag_map.get(topic, "ai")


def load_txt_file(filepath: str) -> str:
    """Read a .txt file and return its content."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def load_pdf_file(filepath: str) -> str:
    """Read a .pdf file and extract text using pdfplumber."""
    try:
        import pdfplumber
        text_parts: list[str] = []
        with pdfplumber.open(filepath) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
        return "\n\n".join(text_parts)
    except ImportError:
        try:
            from pypdf import PdfReader
            reader = PdfReader(filepath)
            return "\n\n".join(
                page.extract_text() for page in reader.pages if page.extract_text()
            )
        except Exception as e:
            logger.error(f"Could not read PDF '{filepath}': {e}")
            return ""


def ingest_all(data_dir: str = DATA_DIR) -> None:
    """
    Main ingestion function. Loads all .txt and .pdf files from data_dir,
    chunks them, and stores them in ChromaDB.

    This is the CLI entry-point (uses Rich console output).
    For programmatic / Streamlit usage call ``ingest_silent()`` instead.
    """
    # Validate config
    try:
        config.validate_config()
    except EnvironmentError as e:
        console.print(f"[bold red]❌ Config Error:[/bold red] {e}")
        sys.exit(1)

    console.print(
        Panel(
            "[bold cyan]🚀 Smart Learning Assistant — Document Ingestion[/bold cyan]\n"
            f"[dim]Data directory:[/dim] {os.path.abspath(data_dir)}\n"
            f"[dim]ChromaDB:[/dim] {os.path.abspath(config.CHROMA_PERSIST_DIR)}\n"
            f"[dim]Collection:[/dim] {config.CHROMA_COLLECTION_NAME}",
            border_style="cyan",
        )
    )

    # Find all supported files
    if not os.path.exists(data_dir):
        console.print(f"[red]❌ Data directory not found:[/red] {data_dir}")
        sys.exit(1)

    supported_extensions = {".txt", ".pdf"}
    files: list[str] = [
        f for f in os.listdir(data_dir)
        if os.path.splitext(f)[1].lower() in supported_extensions
    ]

    if not files:
        console.print(f"[yellow]⚠️  No .txt or .pdf files found in '{data_dir}'[/yellow]")
        sys.exit(0)

    console.print(f"\n[green]Found {len(files)} file(s) to ingest:[/green]")
    for f in files:
        console.print(f"  • {f}")
    console.print()

    all_chunks: list[dict] = []
    summary_rows: list[tuple] = []

    # Process each file with a progress bar
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("[cyan]Processing files...", total=len(files))

        for filename in files:
            filepath = os.path.join(data_dir, filename)
            progress.update(task, description=f"[cyan]Processing: {filename}")

            # Load content
            ext = os.path.splitext(filename)[1].lower()
            if ext == ".txt":
                content = load_txt_file(filepath)
            elif ext == ".pdf":
                content = load_pdf_file(filepath)
            else:
                continue

            if not content.strip():
                logger.warning(f"Empty content for file: {filename}")
                progress.advance(task)
                continue

            # Chunk the content
            chunks = _chunk_text(content, source=filename)
            all_chunks.extend(chunks)

            summary_rows.append((filename, len(content), len(chunks)))
            logger.info(f"[Ingest] {filename}: {len(content)} chars → {len(chunks)} chunks")
            progress.advance(task)

    if not all_chunks:
        console.print("[red]❌ No chunks were generated. Check your data files.[/red]")
        sys.exit(1)

    # Ingest into ChromaDB
    console.print(f"\n[bold]📦 Ingesting {len(all_chunks)} chunks into ChromaDB...[/bold]")
    try:
        ingest_documents(all_chunks)
    except Exception as e:
        console.print(f"[red]❌ Ingestion failed:[/red] {e}")
        logger.exception("Ingestion error")
        sys.exit(1)

    # Verify
    collection = get_collection()
    total_stored = collection.count()

    # Print summary table
    table = Table(title="📄 Ingestion Summary", box=box.ROUNDED, show_header=True, header_style="bold magenta")
    table.add_column("File", style="cyan")
    table.add_column("Characters", justify="right")
    table.add_column("Chunks", justify="right")

    for filename, char_count, chunk_count in summary_rows:
        table.add_row(filename, f"{char_count:,}", str(chunk_count))

    table.add_section()
    table.add_row("[bold]TOTAL[/bold]", "", f"[bold green]{len(all_chunks)}[/bold green]")

    console.print(table)
    console.print(
        Panel(
            f"[bold green]✅ Ingestion Complete![/bold green]\n"
            f"Total chunks stored in ChromaDB: [bold]{total_stored}[/bold]\n"
            f"Collection: [bold]{config.CHROMA_COLLECTION_NAME}[/bold]\n\n"
            f"[dim]Run [bold]python main.py[/bold] or [bold]streamlit run app.py[/bold] to start the assistant.[/dim]",
            border_style="green",
        )
    )


def ingest_silent(data_dir: str = DATA_DIR) -> dict:
    """
    Programmatic ingestion with no Rich console output and no sys.exit calls.
    Safe to call from Streamlit or any other Python code.

    Returns a result dict:
        {
            "success": bool,
            "total_chunks": int,
            "files_processed": list[str],
            "error": str | None,
        }
    """
    result: dict = {"success": False, "total_chunks": 0, "files_processed": [], "error": None}

    try:
        config.validate_config()
    except EnvironmentError as e:
        result["error"] = f"Config error: {e}"
        return result

    if not os.path.exists(data_dir):
        result["error"] = f"Data directory not found: {data_dir}"
        return result

    supported_extensions = {".txt", ".pdf"}
    files: list[str] = [
        f for f in os.listdir(data_dir)
        if os.path.splitext(f)[1].lower() in supported_extensions
    ]

    if not files:
        result["error"] = f"No .txt or .pdf files found in '{data_dir}'"
        return result

    all_chunks: list[dict] = []

    for filename in files:
        filepath = os.path.join(data_dir, filename)
        ext = os.path.splitext(filename)[1].lower()

        try:
            if ext == ".txt":
                content = load_txt_file(filepath)
            elif ext == ".pdf":
                content = load_pdf_file(filepath)
            else:
                continue

            if not content.strip():
                logger.warning(f"Empty content for file: {filename}")
                continue

            chunks = _chunk_text(content, source=filename)
            all_chunks.extend(chunks)
            result["files_processed"].append(filename)
            logger.info(f"[Ingest] {filename}: {len(content)} chars → {len(chunks)} chunks")

        except Exception as e:
            logger.error(f"[Ingest] Failed to process '{filename}': {e}")

    if not all_chunks:
        result["error"] = "No chunks were generated. Check your data files."
        return result

    try:
        ingest_documents(all_chunks)
    except Exception as e:
        result["error"] = f"Ingestion into ChromaDB failed: {e}"
        logger.exception("Ingestion error")
        return result

    result["success"] = True
    result["total_chunks"] = len(all_chunks)
    return result


if __name__ == "__main__":
    ingest_all()
