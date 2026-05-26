"""
workflow/__init__.py — Workflow Package

Exports the compiled LangGraph StateGraph application.
Import `app` from this package to run the full multi-agent pipeline.
"""

from workflow.graph import app

__all__ = ["app"]
