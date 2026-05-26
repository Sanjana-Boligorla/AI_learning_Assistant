"""
app.py — Streamlit UI for the Smart Learning Assistant

Provides a rich interactive web interface showing:
  - Live agent workflow status (which agent is active at each step)
  - Per-step expandable details (intent, chunks, scores, corrections)
  - Quality metrics dashboard with colour-coded score bars
  - Self-correction loop indicator
  - Sources & follow-up topic chips
  - Interaction history sidebar

Usage:
    streamlit run app.py
"""

from __future__ import annotations
import os
import sys
import time
import logging
import json
from datetime import datetime
from typing import Generator

import streamlit as st

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Smart Learning Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Suppress noisy loggers ────────────────────────────────────────────────────
logging.basicConfig(level=logging.WARNING)
for noisy in ["httpx", "chromadb", "openai", "httpcore", "urllib3"]:
    logging.getLogger(noisy).setLevel(logging.ERROR)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main header */
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        text-align: center;
    }
    .main-header h1 { color: #00d4ff; margin: 0; font-size: 2.2rem; }
    .main-header p { color: #a0aec0; margin: 0.5rem 0 0 0; font-size: 1rem; }

    /* Agent step cards */
    .agent-card {
        border: 1px solid #2d3748;
        border-radius: 10px;
        padding: 0.8rem 1rem;
        margin: 0.4rem 0;
        background: #1a202c;
        transition: all 0.3s ease;
    }
    .agent-card.active {
        border-color: #00d4ff;
        background: #0a1628;
        box-shadow: 0 0 12px rgba(0, 212, 255, 0.3);
    }
    .agent-card.done {
        border-color: #48bb78;
        background: #0a1f14;
    }
    .agent-card.blocked {
        border-color: #fc8181;
        background: #2d1515;
    }
    .agent-card.waiting {
        border-color: #4a5568;
        background: #1a202c;
        opacity: 0.6;
    }

    /* Score bars */
    .score-bar-container { margin: 0.3rem 0; }
    .score-label { font-size: 0.85rem; color: #a0aec0; margin-bottom: 2px; }

    /* Tag chips */
    .chip {
        display: inline-block;
        background: #2d3748;
        color: #90cdf4;
        padding: 0.25rem 0.7rem;
        border-radius: 20px;
        font-size: 0.8rem;
        margin: 0.2rem;
        border: 1px solid #4a5568;
    }

    /* Metric cards */
    .metric-card {
        background: #1a202c;
        border: 1px solid #2d3748;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .metric-value { font-size: 2rem; font-weight: bold; }
    .metric-label { font-size: 0.8rem; color: #a0aec0; margin-top: 0.3rem; }

    /* Response box */
    .response-box {
        background: #1a202c;
        border: 1px solid #2d3748;
        border-radius: 10px;
        padding: 1.5rem;
        line-height: 1.7;
    }

    /* History item */
    .history-item {
        background: #1a202c;
        border-left: 3px solid #4a5568;
        padding: 0.5rem 0.8rem;
        margin: 0.3rem 0;
        border-radius: 0 6px 6px 0;
        font-size: 0.85rem;
        cursor: pointer;
    }
    .history-item:hover { border-left-color: #00d4ff; }

    /* Hide Streamlit branding */
    #MainMenu, footer { visibility: hidden; }
    .stDeployButton { display: none; }
</style>
""", unsafe_allow_html=True)


# ── Session State Initialisation ───────────────────────────────────────────────
def _init_session():
    defaults = {
        "history": [],            # List of past interactions
        "current_result": None,   # Latest result dict
        "agent_steps": [],        # Step-by-step agent trace
        "is_processing": False,
        "app_loaded": False,
        "chroma_count": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_session()


# ── Config & App Loading ───────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_app():
    """Load config, validate, and return the compiled LangGraph app."""
    try:
        import config
        config.validate_config()
        from workflow.graph import app
        return app, config
    except EnvironmentError as e:
        return None, str(e)
    except Exception as e:
        return None, str(e)


def get_chroma_count() -> int:
    """Return the number of documents in ChromaDB (never cached — needs live count)."""
    try:
        from retrieval.vector_store import get_collection
        return get_collection().count()
    except Exception:
        return 0


@st.cache_resource(show_spinner=False)
def run_auto_ingest() -> dict:
    """
    Run document ingestion exactly once per app session (cached by st.cache_resource).
    Uses ingest_silent() so there are no Rich console calls or sys.exit() inside Streamlit.
    """
    from ingest import ingest_silent
    return ingest_silent()


# ── Agent Step Definitions ────────────────────────────────────────────────────
AGENT_PIPELINE = [
    {"id": "security",    "name": "🔒 Security Agent",    "desc": "Validates & sanitizes input"},
    {"id": "supervisor",  "name": "🧠 Supervisor Agent",  "desc": "Detects intent & routes workflow"},
    {"id": "retrieval",   "name": "🔍 Retrieval Agent",   "desc": "Hybrid search (BM25 + Semantic + RRF)"},
    {"id": "generation",  "name": "✍️ Generation Agent",  "desc": "GPT-4o generates response"},
    {"id": "reviewer",    "name": "🔎 Reviewer Agent",    "desc": "Evaluates quality & triggers correction"},
    {"id": "evaluation",  "name": "📊 Evaluation Node",   "desc": "DeepEval metrics + logging"},
    {"id": "response",    "name": "✅ Response Assembly",  "desc": "Builds final output"},
]


# ── Helpers ────────────────────────────────────────────────────────────────────
def _score_color(score: float) -> str:
    if score >= 0.8:   return "#48bb78"   # green
    elif score >= 0.6: return "#ecc94b"   # yellow
    return "#fc8181"                       # red


def _score_emoji(score: float) -> str:
    if score >= 0.8:   return "🟢"
    elif score >= 0.6: return "🟡"
    return "🔴"


def _render_score_bar(label: str, score: float, col):
    """Render a labelled progress bar for a score."""
    color = _score_color(score)
    emoji = _score_emoji(score)
    col.markdown(f"**{emoji} {label}**")
    col.progress(min(score, 1.0))
    col.caption(f"{score:.3f}")


def _make_initial_state(query: str) -> dict:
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


def _run_pipeline_with_trace(app, query: str) -> tuple[dict, list[dict]]:
    """
    Run the LangGraph pipeline and capture per-step agent traces.

    Returns:
        (final_result, steps_list)
        steps_list: list of dicts with {agent_id, status, details, duration_ms}
    """
    steps: list[dict] = []
    initial_state = _make_initial_state(query)

    # We stream the graph execution node-by-node using app.stream()
    agent_order = ["security", "supervisor", "retrieval", "generation", "reviewer", "evaluation", "response"]
    step_map: dict[str, dict] = {}

    final_result = initial_state.copy()

    try:
        for node_name, node_output in app.stream(initial_state, stream_mode="updates"):
            # node_output is a dict {node_name: state_updates}
            t_start = time.time()

            # Merge into final result
            if isinstance(node_output, dict):
                for k, v in node_output.items():
                    final_result[k] = v

            duration_ms = int((time.time() - t_start) * 1000)

            # Map node name to agent display name
            agent_id = _map_node_to_agent(node_name)
            details = _extract_step_details(agent_id, node_output, final_result)

            step = {
                "agent_id": agent_id,
                "node_name": node_name,
                "status": "done",
                "details": details,
                "duration_ms": duration_ms,
            }
            steps.append(step)
            step_map[agent_id] = step

    except Exception as e:
        logging.error(f"Pipeline error: {e}")
        # Fallback: run synchronously
        try:
            final_result = app.invoke(initial_state)
            steps = _fake_steps_from_result(final_result)
        except Exception as e2:
            st.error(f"Pipeline failed: {e2}")
            return initial_state, []

    return final_result, steps


def _map_node_to_agent(node_name: str) -> str:
    """Map LangGraph node names to our agent IDs."""
    mapping = {
        "security": "security",
        "blocked": "security",
        "supervisor": "supervisor",
        "retrieval": "retrieval",
        "generation": "generation",
        "reviewer": "reviewer",
        "evaluation": "evaluation",
        "response": "response",
    }
    return mapping.get(node_name, node_name)


def _extract_step_details(agent_id: str, node_output: dict, full_state: dict) -> dict:
    """Extract relevant details from a node's output for display."""
    details: dict = {}

    if agent_id == "security":
        details["security_passed"] = full_state.get("security_passed", False)
        details["reason"] = full_state.get("security_reason", "")
        details["sanitized_query"] = full_state.get("sanitized_query", "")[:200]

    elif agent_id == "supervisor":
        details["intent"] = full_state.get("intent", "")
        details["workflow_type"] = full_state.get("workflow_type", "")

    elif agent_id == "retrieval":
        chunks = full_state.get("retrieved_chunks", [])
        details["num_chunks"] = len(chunks)
        details["method"] = full_state.get("retrieval_method", "")
        details["top_sources"] = list({c.get("source", "") for c in chunks[:5]})
        details["top_scores"] = [round(c.get("score", 0.0), 3) for c in chunks[:3]]

    elif agent_id == "generation":
        resp = full_state.get("generated_response", "")
        details["response_preview"] = resp[:300] + "..." if len(resp) > 300 else resp
        details["correction_count"] = full_state.get("correction_count", 0)
        details["used_feedback"] = full_state.get("correction_count", 0) > 0

    elif agent_id == "reviewer":
        details["faithfulness"] = full_state.get("faithfulness_score", 0.0)
        details["relevance"] = full_state.get("relevance_score", 0.0)
        details["hallucination"] = full_state.get("hallucination_detected", False)
        details["overall"] = full_state.get("overall_quality_score", 0.0)
        details["correction_needed"] = full_state.get("correction_needed", False)
        details["feedback"] = full_state.get("reviewer_feedback", "")

    elif agent_id == "evaluation":
        details["deepeval"] = full_state.get("deepeval_scores", {})
        details["passed"] = full_state.get("evaluation_passed", False)

    elif agent_id == "response":
        details["confidence"] = full_state.get("confidence_score", 0.0)
        details["sources"] = full_state.get("sources", [])
        details["follow_ups"] = full_state.get("follow_up_topics", [])

    return details


def _fake_steps_from_result(result: dict) -> list[dict]:
    """Generate a steps list from a completed result (fallback)."""
    steps = []
    for agent in AGENT_PIPELINE:
        agent_id = agent["id"]
        details = _extract_step_details(agent_id, {}, result)
        steps.append({
            "agent_id": agent_id,
            "node_name": agent_id,
            "status": "done",
            "details": details,
            "duration_ms": 0,
        })
    return steps


# ── Sidebar ────────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown("## 🎓 Smart Learning Assistant")
        st.markdown("---")

        # System status
        st.markdown("### ⚙️ System Status")
        app_result, config_or_err = load_app()
        chroma_count = get_chroma_count()

        if app_result is not None:
            st.success("✅ LangGraph App Ready")
        else:
            st.error(f"❌ App Error: {config_or_err}")

        if chroma_count > 0:
            st.success(f"✅ ChromaDB: {chroma_count} chunks")
        else:
            st.info("⏳ ChromaDB empty — auto-ingestion will run on startup")

        st.markdown("---")

        # Quick examples
        st.markdown("### 💡 Example Queries")
        examples = [
            "Explain how Transformers work",
            "Summarize RAG systems",
            "Quiz me on LLM evaluation",
            "Create study notes on multi-agent AI",
            "What is Reciprocal Rank Fusion?",
            "How does self-attention work?",
            "Explain BM25 vs semantic search",
        ]
        for ex in examples:
            if st.button(ex, key=f"ex_{ex[:20]}", use_container_width=True):
                st.session_state["prefill_query"] = ex
                st.rerun()

        st.markdown("---")

        # Interaction history
        st.markdown("### 📜 History")
        if st.session_state["history"]:
            for i, item in enumerate(reversed(st.session_state["history"][-10:])):
                intent_emoji = {"explain": "📖", "summarize": "📝", "quiz": "❓", "notes": "📋", "general": "💬"}.get(
                    item.get("intent", "general"), "💬"
                )
                score = item.get("confidence_score", 0.0)
                score_emoji = _score_emoji(score)
                with st.expander(f"{intent_emoji} {item['query'][:40]}... {score_emoji}", expanded=False):
                    st.caption(f"Intent: {item.get('intent', '?')} | Confidence: {score:.2f}")
                    st.caption(f"Time: {item.get('timestamp', '')}")
                    if st.button("Load", key=f"hist_{i}"):
                        st.session_state["prefill_query"] = item["query"]
                        st.rerun()
        else:
            st.caption("No history yet. Ask your first question!")

        st.markdown("---")
        st.caption("Built with LangGraph · GPT-4o · ChromaDB · DeepEval")


# ── Agent Pipeline Visualiser ──────────────────────────────────────────────────
def render_pipeline_status(steps: list[dict], is_processing: bool = False, current_step_idx: int = -1):
    """Render the live agent pipeline status."""
    st.markdown("### 🔄 Agent Pipeline")

    done_ids = {s["agent_id"] for s in steps}
    blocked = any(s["agent_id"] == "security" and not s.get("details", {}).get("security_passed", True)
                  for s in steps)

    for i, agent in enumerate(AGENT_PIPELINE):
        agent_id = agent["id"]
        step_data = next((s for s in steps if s["agent_id"] == agent_id), None)

        if step_data:
            status = "blocked" if (agent_id == "security" and
                                    not step_data.get("details", {}).get("security_passed", True)) else "done"
            icon = "✅" if status == "done" else "🚫"
            duration = step_data.get("duration_ms", 0)
            label = f"{icon} {agent['name']}"
            caption = f"{agent['desc']} • {duration}ms" if duration > 0 else agent['desc']
        elif is_processing and i == current_step_idx:
            label = f"🔄 {agent['name']}"
            caption = f"{agent['desc']} • running..."
            status = "active"
        else:
            label = f"⏳ {agent['name']}"
            caption = agent['desc']
            status = "waiting"

        # Render with expandable details
        if step_data and step_data.get("details"):
            with st.expander(label, expanded=False):
                st.caption(caption)
                _render_step_details(agent_id, step_data["details"])
        else:
            st.markdown(f"**{label}**")
            st.caption(caption)

        # Draw connector arrow (not after last item)
        if i < len(AGENT_PIPELINE) - 1:
            correction = (agent_id == "reviewer" and
                          step_data and step_data.get("details", {}).get("correction_needed", False))
            if correction:
                st.markdown("↩️ *Self-correction loop → back to Generation*")
            else:
                st.markdown("↓")


def _render_step_details(agent_id: str, details: dict):
    """Render detailed info inside each agent's expander."""
    if agent_id == "security":
        passed = details.get("security_passed", False)
        st.markdown(f"**Status:** {'✅ Passed' if passed else '🚫 Blocked'}")
        if details.get("reason"):
            st.markdown(f"**Reason:** {details['reason']}")
        if details.get("sanitized_query"):
            st.markdown(f"**Sanitized Query:** `{details['sanitized_query']}`")

    elif agent_id == "supervisor":
        intent = details.get("intent", "?")
        wtype = details.get("workflow_type", "?")
        col1, col2 = st.columns(2)
        col1.metric("Intent", intent.upper())
        col2.metric("Workflow", wtype.capitalize())

    elif agent_id == "retrieval":
        n = details.get("num_chunks", 0)
        method = details.get("method", "")
        sources = details.get("top_sources", [])
        scores = details.get("top_scores", [])
        st.markdown(f"**Method:** `{method}` | **Chunks:** {n}")
        if sources:
            st.markdown("**Sources:**")
            for s in sources:
                st.markdown(f"  • `{s}`")
        if scores:
            st.markdown(f"**Top relevance scores:** {scores}")

    elif agent_id == "generation":
        preview = details.get("response_preview", "")
        correction = details.get("correction_count", 0)
        if correction > 0:
            st.info(f"🔄 Self-correction round #{correction}")
        if preview:
            st.markdown("**Response preview:**")
            st.caption(preview)

    elif agent_id == "reviewer":
        f = details.get("faithfulness", 0.0)
        r = details.get("relevance", 0.0)
        h = details.get("hallucination", False)
        o = details.get("overall", 0.0)
        correction = details.get("correction_needed", False)

        col1, col2, col3 = st.columns(3)
        col1.metric("Faithfulness", f"{f:.2f}")
        col2.metric("Relevance", f"{r:.2f}")
        col3.metric("Overall", f"{o:.2f}")
        st.markdown(f"**Hallucination:** {'🔴 Detected' if h else '🟢 None'}")
        if correction:
            st.warning(f"⚠️ Correction triggered\n**Feedback:** {details.get('feedback', '')}")
        elif details.get("feedback"):
            st.caption(f"Feedback: {details.get('feedback', '')}")

    elif agent_id == "evaluation":
        deepeval = details.get("deepeval", {})
        passed = details.get("passed", False)
        st.markdown(f"**DeepEval:** {'✅ Passed' if passed else '❌ Marginal'}")
        if deepeval:
            cols = st.columns(3)
            cols[0].metric("Relevancy", f"{deepeval.get('answer_relevancy', 0):.2f}")
            cols[1].metric("Faithfulness", f"{deepeval.get('faithfulness', 0):.2f}")
            cols[2].metric("Hallucination", f"{deepeval.get('hallucination', 0):.2f}")

    elif agent_id == "response":
        conf = details.get("confidence", 0.0)
        sources = details.get("sources", [])
        follow_ups = details.get("follow_ups", [])
        st.metric("Confidence Score", f"{conf:.3f}")
        if sources:
            st.markdown(f"**Sources:** {', '.join(f'`{s}`' for s in sources)}")
        if follow_ups:
            st.markdown("**Suggested follow-ups:**")
            for q in follow_ups:
                st.caption(f"• {q}")


# ── Main Response Display ──────────────────────────────────────────────────────
def render_response(result: dict):
    """Render the main response panel with all metrics."""
    final_response = result.get("final_response", "No response generated.")
    confidence = result.get("confidence_score", 0.0)
    faithfulness = result.get("faithfulness_score", 0.0)
    relevance = result.get("relevance_score", 0.0)
    hallucination = result.get("hallucination_detected", False)
    overall = result.get("overall_quality_score", 0.0)
    sources = result.get("sources", [])
    follow_ups = result.get("follow_up_topics", [])
    correction_count = result.get("correction_count", 0)
    intent = result.get("intent", "general")
    evaluation_passed = result.get("evaluation_passed", False)
    deepeval = result.get("deepeval_scores", {})

    intent_emoji = {"explain": "📖", "summarize": "📝", "quiz": "❓", "notes": "📋", "general": "💬"}.get(intent, "💬")

    # ── Confidence badge ──────────────────────────────────────────────────────
    conf_color = _score_color(confidence)
    st.markdown(
        f"<div style='text-align:center; margin-bottom:1rem;'>"
        f"<span style='background:{conf_color}; color:black; padding:0.4rem 1.2rem; "
        f"border-radius:20px; font-weight:bold; font-size:1.1rem;'>"
        f"Confidence: {confidence:.0%}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # ── Response text ─────────────────────────────────────────────────────────
    st.markdown(f"#### {intent_emoji} Response")
    st.markdown(final_response)

    st.markdown("---")

    # ── Quality metrics ───────────────────────────────────────────────────────
    st.markdown("#### 📊 Quality Metrics")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Faithfulness", f"{faithfulness:.2f}", help="Grounded in retrieved context (0–1)")
    c2.metric("Relevance", f"{relevance:.2f}", help="Directly answers the query (0–1)")
    c3.metric("Overall Quality", f"{overall:.2f}", help="Weighted composite score (0–1)")
    c4.metric("Confidence", f"{confidence:.2f}", help="Final confidence score")

    # Score progress bars
    b1, b2, b3 = st.columns(3)
    with b1:
        st.caption("Faithfulness")
        st.progress(faithfulness)
    with b2:
        st.caption("Relevance")
        st.progress(relevance)
    with b3:
        st.caption("Overall Quality")
        st.progress(overall)

    # Hallucination indicator
    if hallucination:
        st.error("⚠️ Hallucination detected — response may contain unverified claims")
    else:
        st.success("✅ No hallucination detected — response is grounded in context")

    # Self-correction indicator
    if correction_count > 0:
        st.info(f"🔄 Self-correction applied: {correction_count} iteration(s) to improve quality")

    # DeepEval scores
    if deepeval:
        with st.expander("📈 DeepEval Scores", expanded=False):
            dc1, dc2, dc3 = st.columns(3)
            dc1.metric("Answer Relevancy", f"{deepeval.get('answer_relevancy', 0):.2f}")
            dc2.metric("Faithfulness", f"{deepeval.get('faithfulness', 0):.2f}")
            dc3.metric("Hallucination Score", f"{deepeval.get('hallucination', 0):.2f}")
            passed = deepeval.get("passed", False)
            if passed:
                st.success("✅ All DeepEval metrics passed")
            else:
                st.warning("⚠️ Some DeepEval metrics below threshold")

    st.markdown("---")

    # ── Sources ───────────────────────────────────────────────────────────────
    if sources:
        st.markdown("#### 📁 Sources")
        source_html = " ".join(
            f"<span class='chip'>📄 {s}</span>" for s in sources
        )
        st.markdown(source_html, unsafe_allow_html=True)

    # ── Follow-up Topics ──────────────────────────────────────────────────────
    if follow_ups:
        st.markdown("#### 💡 Suggested Follow-up Questions")
        for i, q in enumerate(follow_ups, 1):
            col_q, col_btn = st.columns([5, 1])
            col_q.markdown(f"**{i}.** {q}")
            if col_btn.button("Ask →", key=f"followup_{i}"):
                st.session_state["prefill_query"] = q
                st.rerun()


# ── Main App Layout ────────────────────────────────────────────────────────────
def main():
    render_sidebar()

    # ── Header ───────────────────────────────────────────────────────────────
    st.markdown("""
    <div class='main-header'>
        <h1>🎓 Smart Learning Assistant</h1>
        <p>AI-Powered Multi-Agent System · GPT-4o · LangGraph · ChromaDB · BM25 · DeepEval</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Load App ──────────────────────────────────────────────────────────────
    langgraph_app, config_or_err = load_app()
    if langgraph_app is None:
        st.error(f"❌ Failed to load the assistant: {config_or_err}")
        st.info("Please check your `.env` file and ensure `OPENAI_API_KEY` is set.")
        st.stop()

    # ── Auto-Ingestion (runs once on first startup if ChromaDB is empty) ─────
    chroma_count = get_chroma_count()
    if chroma_count == 0:
        with st.status("📚 First-time setup: ingesting documents into ChromaDB…", expanded=True) as status:
            st.write("Loading and chunking data files from `./data/`…")
            ingest_result = run_auto_ingest()
            if ingest_result.get("success"):
                n = ingest_result["total_chunks"]
                files = ingest_result["files_processed"]
                st.write(f"✅ Ingested **{n} chunks** from {len(files)} file(s): {', '.join(files)}")
                status.update(label=f"✅ Ingestion complete — {n} chunks ready!", state="complete", expanded=False)
                # Rerun so the rest of the app picks up the freshly-populated collection
                st.rerun()
            else:
                err = ingest_result.get("error", "Unknown error")
                status.update(label="❌ Ingestion failed", state="error", expanded=True)
                st.error(f"Auto-ingestion failed: {err}")
                st.info("You can still try running `python ingest.py` manually in your terminal.")
                st.stop()
    # Re-read count after potential ingest
    chroma_count = get_chroma_count()

    # ── Query Input ───────────────────────────────────────────────────────────
    prefill = st.session_state.pop("prefill_query", "") if "prefill_query" in st.session_state else ""

    query = st.text_area(
        "🔍 Enter your learning query:",
        value=prefill,
        height=80,
        placeholder="e.g. Explain how Transformers work in simple words",
        key="query_input",
    )

    col_btn, col_clear = st.columns([1, 5])
    ask_clicked = col_btn.button("🚀 Ask", type="primary", use_container_width=True)
    if col_clear.button("🗑️ Clear", use_container_width=False):
        st.session_state["current_result"] = None
        st.session_state["agent_steps"] = []
        st.rerun()

    # ── Pipeline Execution ────────────────────────────────────────────────────
    if ask_clicked and query.strip():
        st.session_state["is_processing"] = True
        st.session_state["current_result"] = None
        st.session_state["agent_steps"] = []

        # Two-column layout: pipeline on left, response on right
        left_col, right_col = st.columns([1, 2])

        with left_col:
            st.markdown("### 🔄 Agent Pipeline")
            pipeline_placeholder = st.empty()

            # Show waiting state
            with pipeline_placeholder.container():
                for agent in AGENT_PIPELINE:
                    st.markdown(f"⏳ **{agent['name']}**")
                    st.caption(agent["desc"])
                    if AGENT_PIPELINE.index(agent) < len(AGENT_PIPELINE) - 1:
                        st.markdown("↓")

        with right_col:
            response_placeholder = st.empty()
            with response_placeholder.container():
                st.info("⚙️ Running multi-agent pipeline... please wait.")

        # Run pipeline
        with st.spinner("Processing through all agents..."):
            result, steps = _run_pipeline_with_trace(langgraph_app, query.strip())

        st.session_state["current_result"] = result
        st.session_state["agent_steps"] = steps
        st.session_state["is_processing"] = False

        # Save to history
        st.session_state["history"].append({
            "query": query.strip(),
            "intent": result.get("intent", "general"),
            "confidence_score": result.get("confidence_score", 0.0),
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        })

        st.rerun()

    # ── Display Results ───────────────────────────────────────────────────────
    if st.session_state.get("current_result"):
        result = st.session_state["current_result"]
        steps = st.session_state.get("agent_steps", [])

        left_col, right_col = st.columns([1, 2])

        with left_col:
            render_pipeline_status(steps, is_processing=False)

        with right_col:
            security_passed = result.get("security_passed", False)
            if not security_passed:
                st.error("🚫 Query Blocked by Security Agent")
                reason = result.get("security_reason", "")
                if reason:
                    st.markdown(f"**Reason:** {reason}")
                st.markdown(result.get("final_response", ""))
            else:
                render_response(result)

    elif not ask_clicked:
        # Welcome state
        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("""
            **📖 Explain**
            > "Explain how self-attention works"

            Get detailed explanations with examples and analogies.
            """)
        with c2:
            st.markdown("""
            **❓ Quiz**
            > "Give me a quiz on RAG systems"

            Test your knowledge with MCQs and answer explanations.
            """)
        with c3:
            st.markdown("""
            **📋 Study Notes**
            > "Create notes on multi-agent AI"

            Get structured notes with headings, definitions, and glossary.
            """)


if __name__ == "__main__":
    main()
