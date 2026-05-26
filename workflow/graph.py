"""
workflow/graph.py — LangGraph StateGraph: Multi-Agent Workflow

Defines the full multi-agent pipeline as a directed graph using LangGraph's
StateGraph. Each node is an agent function; edges control routing and looping.

Graph Structure:
  [START]
     │
     ▼
  [security_node]
     │
     ├─ security_passed=False ──► [blocked_node] ──► [END]
     │
     ▼
  [supervisor_node]
     │
     ▼
  [retrieval_node]
     │
     ▼
  [generation_node]
     │
     ▼
  [reviewer_node]
     │
     ├─ correction_needed=True ──► [generation_node]  (self-correction loop)
     │
     ▼
  [evaluation_node]   (runs DeepEval + logs)
     │
     ▼
  [response_node]     (builds final_response, confidence, sources, follow-ups)
     │
     ▼
  [END]
"""

from __future__ import annotations
import logging

from langgraph.graph import StateGraph, START, END

from memory.state import AgentState
from agents.security import security_agent
from agents.supervisor import supervisor_agent
from agents.retrieval_agent import retrieval_agent
from agents.generation import generation_agent
from agents.reviewer import reviewer_agent
from evaluation.deepeval_metrics import run_deepeval
from evaluation.logger import log_interaction

import config

logger = logging.getLogger(__name__)


# ── Node Functions ─────────────────────────────────────────────────────────────

def security_node(state: AgentState) -> AgentState:
    """Security validation node."""
    logger.info("[Graph] → security_node")
    return security_agent(state)


def blocked_node(state: AgentState) -> AgentState:
    """
    Blocked node: returns a safe rejection message when security fails.
    Called when security_passed=False.
    """
    logger.warning("[Graph] → blocked_node (query was rejected by security)")
    reason = state.get("security_reason", "Your request could not be processed.")
    safe_message = (
        "🔒 **Your request was blocked by the security layer.**\n\n"
        f"**Reason:** {reason}\n\n"
        "This assistant is designed for educational queries about AI, machine learning, "
        "and related topics. Please rephrase your question and try again.\n\n"
        "**Examples of valid queries:**\n"
        "- Explain how Transformers work\n"
        "- Summarize RAG systems\n"
        "- Give me a quiz on LLM evaluation\n"
        "- Create study notes on multi-agent AI"
    )
    return {
        **state,
        "final_response": safe_message,
        "confidence_score": 0.0,
        "sources": [],
        "follow_up_topics": [],
        "evaluation_passed": False,
    }


def supervisor_node(state: AgentState) -> AgentState:
    """Supervisor / intent classification node."""
    logger.info("[Graph] → supervisor_node")
    return supervisor_agent(state)


def retrieval_node(state: AgentState) -> AgentState:
    """Hybrid retrieval node."""
    logger.info("[Graph] → retrieval_node")
    return retrieval_agent(state)


def generation_node(state: AgentState) -> AgentState:
    """LLM generation node."""
    logger.info(f"[Graph] → generation_node (correction_count={state.get('correction_count', 0)})")
    return generation_agent(state)


def reviewer_node(state: AgentState) -> AgentState:
    """Quality review and self-correction decision node."""
    logger.info("[Graph] → reviewer_node")
    return reviewer_agent(state)


def evaluation_node(state: AgentState) -> AgentState:
    """DeepEval metrics + interaction logging node."""
    logger.info("[Graph] → evaluation_node")

    # Run DeepEval
    deepeval_scores = run_deepeval(state)
    evaluation_passed = deepeval_scores.get("passed", False)

    updated_state = {
        **state,
        "deepeval_scores": deepeval_scores,
        "evaluation_passed": evaluation_passed,
    }

    # Log the interaction
    try:
        log_interaction(updated_state)
    except Exception as e:
        logger.error(f"[Graph] Logging failed: {e}")

    return updated_state


def response_node(state: AgentState) -> AgentState:
    """
    Final response assembly node.
    Builds final_response, confidence_score, sources, and follow_up_topics.
    Applies a final safety net: if confidence is extremely low AND hallucination
    was detected, replaces the response with an out-of-scope message.
    """
    logger.info("[Graph] → response_node")

    generated = state.get("generated_response", "")
    chunks = state.get("retrieved_chunks", [])
    quality = state.get("overall_quality_score", 0.0)
    hallucination = state.get("hallucination_detected", False)
    deepeval = state.get("deepeval_scores", {})

    # Compute confidence score: blend overall_quality with deepeval pass rate
    deepeval_avg = _average_deepeval(deepeval)
    confidence_score = round((quality * 0.6 + deepeval_avg * 0.4), 4)

    # ── Final safety net ──────────────────────────────────────────────────────
    # If confidence is very low AND hallucination detected, the model fabricated
    # an answer from outside the knowledge base. Replace with scope message.
    OUT_OF_SCOPE_FINAL = (
        "⚠️ **This question is outside my knowledge base.**\n\n"
        "I am a **Smart Learning Assistant** specialised in AI and Machine Learning topics:\n\n"
        "- 🤖 **Transformer architecture** (BERT, GPT, attention mechanisms)\n"
        "- 🔍 **RAG systems** (retrieval, embeddings, vector databases, hybrid search)\n"
        "- 🧠 **Multi-agent AI** (LangGraph, CrewAI, agent orchestration)\n"
        "- 📊 **LLM evaluation** (DeepEval, RAGAS, faithfulness, hallucination detection)\n\n"
        "Please ask me something related to these topics!"
    )

    if confidence_score < 0.25 and hallucination:
        logger.warning(
            f"[Graph] Final safety net triggered: confidence={confidence_score:.2f}, "
            f"hallucination={hallucination}. Replacing with out-of-scope message."
        )
        return {
            **state,
            "final_response": OUT_OF_SCOPE_FINAL,
            "confidence_score": 0.0,
            "sources": [],
            "follow_up_topics": [
                "Explain how Transformers work",
                "Summarize RAG systems",
                "Quiz me on LLM evaluation",
            ],
        }

    # Extract unique source filenames
    sources: list[str] = list({
        chunk.get("source", "unknown")
        for chunk in chunks
        if chunk.get("source")
    })

    # Generate follow-up topics using LLM
    follow_up_topics = _generate_follow_ups(state)

    # Build final response (add source attribution only for in-scope answers)
    final_response = generated
    if sources and "[OUT_OF_SCOPE" not in state.get("generation_prompt", ""):
        sources_str = ", ".join(sources)
        final_response += f"\n\n---\n📚 **Sources:** {sources_str}"

    return {
        **state,
        "final_response": final_response,
        "confidence_score": confidence_score,
        "sources": sources,
        "follow_up_topics": follow_up_topics,
    }


# ── Routing Functions ──────────────────────────────────────────────────────────

def _route_security(state: AgentState) -> str:
    """Route based on security check result."""
    if state.get("security_passed", False):
        return "supervisor"
    return "blocked"


def _route_reviewer(state: AgentState) -> str:
    """Route based on whether self-correction is needed."""
    if state.get("correction_needed", False):
        logger.info("[Graph] Self-correction triggered → looping back to generation")
        return "generation"
    return "evaluation"


# ── Graph Construction ─────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    """Build and return the compiled LangGraph StateGraph."""
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("security", security_node)
    graph.add_node("blocked", blocked_node)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("retrieval", retrieval_node)
    graph.add_node("generation", generation_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_node("evaluation", evaluation_node)
    graph.add_node("response", response_node)

    # Add edges: START → security
    graph.add_edge(START, "security")

    # Conditional: security → supervisor or blocked
    graph.add_conditional_edges(
        "security",
        _route_security,
        {
            "supervisor": "supervisor",
            "blocked": "blocked",
        },
    )

    # blocked → END
    graph.add_edge("blocked", END)

    # supervisor → retrieval → generation → reviewer
    graph.add_edge("supervisor", "retrieval")
    graph.add_edge("retrieval", "generation")
    graph.add_edge("generation", "reviewer")

    # Conditional: reviewer → generation (correction) or evaluation
    graph.add_conditional_edges(
        "reviewer",
        _route_reviewer,
        {
            "generation": "generation",
            "evaluation": "evaluation",
        },
    )

    # evaluation → response → END
    graph.add_edge("evaluation", "response")
    graph.add_edge("response", END)

    return graph


# ── Compile the graph ──────────────────────────────────────────────────────────
_graph = build_graph()
app = _graph.compile()

logger.info("[Graph] LangGraph StateGraph compiled successfully.")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _average_deepeval(deepeval: dict) -> float:
    """Compute average of DeepEval metric scores."""
    scores = [v for k, v in deepeval.items() if k != "passed" and isinstance(v, (int, float))]
    if not scores:
        return 0.5
    return sum(scores) / len(scores)


def _generate_follow_ups(state: AgentState) -> list[str]:
    """Use LLM to generate 3 follow-up question suggestions."""
    try:
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import SystemMessage, HumanMessage
        import re

        query = state.get("sanitized_query", "")
        intent = state.get("intent", "general")

        llm = ChatOpenAI(
            model=config.LLM_MODEL,
            api_key=config.OPENAI_API_KEY,
            temperature=0.7,
        )

        prompt = (
            f"A student asked: '{query}'\n"
            f"Intent: {intent}\n\n"
            "Generate exactly 3 short follow-up questions a curious student might ask next. "
            "Return ONLY a JSON array of 3 strings, e.g.: [\"Question 1?\", \"Question 2?\", \"Question 3?\"]"
        )

        response = llm.invoke([
            SystemMessage(content="You are an educational assistant generating follow-up questions."),
            HumanMessage(content=prompt),
        ])

        content = response.content.strip()
        # Extract JSON array
        match = re.search(r'\[.*?\]', content, re.DOTALL)
        if match:
            topics = __import__("json").loads(match.group())
            if isinstance(topics, list):
                return [str(t) for t in topics[:3]]
    except Exception as e:
        logger.warning(f"[Graph] Follow-up generation failed: {e}")

    return [
        "Can you explain this in more detail?",
        "What are the key differences from related concepts?",
        "Can you give me a quiz on this topic?",
    ]
