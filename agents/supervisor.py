"""
agents/supervisor.py — Supervisor / Planner Agent

Responsibilities:
  1. Detect the user's intent from their sanitized query.
  2. Determine the appropriate workflow type.
  3. Route to the correct downstream agents.

Valid intents: explain | summarize | quiz | notes | general
Workflow types: sequential | reflection

Uses a structured JSON LLM response for deterministic routing.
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

SYSTEM_PROMPT = """You are a supervisor agent for an AI-powered educational learning assistant.

Your job is to analyse the user's query and determine:
1. The INTENT — what type of response the user wants.
2. The WORKFLOW_TYPE — how complex the task is.

INTENT options (choose exactly one):
- "explain"   → User wants a detailed explanation of a concept with examples
- "summarize" → User wants a concise summary or overview of a topic
- "quiz"      → User wants quiz questions or wants to test their knowledge
- "notes"     → User wants structured study notes, definitions, or outlines
- "general"   → Conversational question, comparison, or anything else

WORKFLOW_TYPE options:
- "reflection" → Complex tasks that benefit from self-correction: explain, summarize
- "sequential" → Simpler tasks: quiz, notes, general

Respond with ONLY a valid JSON object (no markdown, no explanation):
{"intent": "<one of the 5 intents>", "workflow_type": "<reflection or sequential>"}"""


def supervisor_agent(state: AgentState) -> AgentState:
    """
    LangGraph node: Supervisor / Planner Agent.

    Detects intent and workflow_type from the sanitized query.
    Updates state with: intent, workflow_type.

    Args:
        state: Current AgentState

    Returns:
        Updated AgentState with intent and workflow_type populated.
    """
    query = state.get("sanitized_query", state.get("user_query", ""))
    logger.info(f"[Supervisor] Classifying intent for: '{query[:80]}...'")

    try:
        llm = ChatOpenAI(
            model=config.LLM_MODEL,
            api_key=config.OPENAI_API_KEY,
            temperature=0,
        )

        response = llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"User query: {query}"),
        ])

        content = response.content.strip()

        # Extract JSON (robust against markdown code fences)
        json_match = re.search(r'\{[^{}]*\}', content, re.DOTALL)
        if json_match:
            parsed = json.loads(json_match.group())
        else:
            parsed = json.loads(content)

        intent = str(parsed.get("intent", "general")).lower()
        workflow_type = str(parsed.get("workflow_type", "sequential")).lower()

        # Validate intent
        valid_intents = {"explain", "summarize", "quiz", "notes", "general"}
        if intent not in valid_intents:
            logger.warning(f"[Supervisor] Invalid intent '{intent}', defaulting to 'general'")
            intent = "general"

        # Validate workflow_type
        if workflow_type not in {"reflection", "sequential"}:
            workflow_type = "reflection" if intent in {"explain", "summarize"} else "sequential"

        logger.info(f"[Supervisor] Intent='{intent}' | WorkflowType='{workflow_type}'")

        return {
            **state,
            "intent": intent,
            "workflow_type": workflow_type,
        }

    except Exception as e:
        logger.error(f"[Supervisor] Failed to classify intent: {e}. Defaulting to 'general/sequential'.")
        return {
            **state,
            "intent": "general",
            "workflow_type": "sequential",
        }
