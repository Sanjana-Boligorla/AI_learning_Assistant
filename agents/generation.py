"""
agents/generation.py — Generation Agent

Responsibilities:
  1. Select the appropriate prompt template based on detected intent.
  2. Build a context-augmented prompt from retrieved chunks.
  3. Incorporate reviewer feedback if self-correction is active.
  4. Call GPT-4o and store the generated response.

Intent-specific templates:
  - explain   → Clear explanation with examples
  - summarize → Concise bullet-point summary with key takeaways
  - quiz       → 3-5 multiple choice questions with answers
  - notes      → Structured study notes with headings and definitions
  - general    → Helpful conversational response
"""

from __future__ import annotations
import logging

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

import config
from memory.state import AgentState

logger = logging.getLogger(__name__)

# ── Prompt Templates per Intent ───────────────────────────────────────────────

import re as _re

# Topics this assistant is designed to answer about.
# Use whole-word patterns to avoid false matches like "ai" inside "maggi".
ALLOWED_TOPIC_PATTERNS = [
    r"\btransformer\b", r"\battention\b", r"\bbert\b", r"\bgpt\b",
    r"\bneural network\b", r"\bnlp\b", r"\bmulti.agent\b", r"\blanggraph\b",
    r"\bcrewai\b", r"\bagent\b", r"\borchestration\b",
    r"\brag\b", r"\bretrieval\b", r"\bembedding\b", r"\bvector\b",
    r"\bchromadb\b", r"\bbm25\b", r"\bhybrid search\b",
    r"\bevaluation\b", r"\bdeepeval\b", r"\bragas\b",
    r"\bfaithfulness\b", r"\bhallucination\b", r"\bllm\b",
    r"\bmachine learning\b", r"\bdeep learning\b",
    r"\bartificial intelligence\b",
    r"\blanguage model\b", r"\bprompt\b", r"\bfine.tun\b",
    r"\btokeniz\b", r"\bencoder\b", r"\bdecoder\b",
    r"\bsummariz\b", r"\bclassif\b", r"\bsemantic\b",
]

_COMPILED_TOPIC_PATTERNS = [
    _re.compile(p, _re.IGNORECASE) for p in ALLOWED_TOPIC_PATTERNS
]

OUT_OF_SCOPE_RESPONSE = (
    "⚠️ **This question is outside my knowledge base.**\n\n"
    "I am a **Smart Learning Assistant** specialised in AI and Machine Learning topics, including:\n\n"
    "- 🤖 **Transformer architecture** (BERT, GPT, attention mechanisms)\n"
    "- 🔍 **RAG systems** (retrieval, embeddings, vector databases, hybrid search)\n"
    "- 🧠 **Multi-agent AI** (LangGraph, CrewAI, agent orchestration)\n"
    "- 📊 **LLM evaluation** (DeepEval, RAGAS, faithfulness, hallucination detection)\n\n"
    "Please ask me something related to these topics!\n\n"
    "**Example queries:**\n"
    "- *Explain how Transformers work*\n"
    "- *Summarize RAG systems*\n"
    "- *Quiz me on LLM evaluation*\n"
    "- *Create study notes on multi-agent AI*"
)

SYSTEM_PROMPTS: dict[str, str] = {
    "explain": """You are an expert educational tutor. Your task is to provide a CLEAR, DETAILED EXPLANATION of the requested concept.

Guidelines:
- Start with a simple, intuitive definition.
- Build up complexity step by step.
- Use concrete real-world examples and analogies.
- Include any relevant formulas, diagrams (as ASCII), or comparisons.
- End with a 2-sentence summary of the key insight.
- Use ONLY information from the provided context. Do not invent facts.
- If the context does not contain relevant information about the query, say "I don't have information about this topic in my knowledge base" — do NOT fabricate an answer.
- Format with markdown headings and bullet points for readability.""",

    "summarize": """You are an expert summarizer. Your task is to create a CONCISE, WELL-STRUCTURED SUMMARY.

Guidelines:
- Start with a 1-sentence TL;DR.
- Provide 5-8 key bullet points covering the most important concepts.
- Add a "Key Takeaways" section at the end with 3 actionable insights.
- Be concise — remove all unnecessary words.
- Use ONLY information from the provided context. Do not invent facts.
- If the context does not contain relevant information about the query, say "I don't have information about this topic in my knowledge base" — do NOT fabricate an answer.
- Format cleanly with markdown.""",

    "quiz": """You are an educational quiz designer. Generate a QUIZ to test understanding of the topic.

Guidelines:
- Create exactly 4 multiple choice questions (A, B, C, D options).
- Each question should test a distinct concept from the context.
- Include the correct answer clearly marked after each question.
- Vary difficulty: 1 easy, 2 medium, 1 hard question.
- At the end, add a brief explanation for each correct answer.
- Use ONLY information from the provided context.
- If the context does not contain relevant information about the query, say "I don't have information about this topic in my knowledge base" — do NOT fabricate questions.
- Format clearly with question numbers and answer options.""",

    "notes": """You are an expert study note creator. Create STRUCTURED STUDY NOTES for the topic.

Guidelines:
- Use a hierarchical structure: ## Main Topic → ### Sub-topics → bullet points.
- Include: Key Definitions, Core Concepts, Important Formulas/Algorithms, Real-World Applications.
- Add a Glossary section with 5-8 key terms and their definitions.
- Make it scannable — use bold for key terms.
- Use ONLY information from the provided context. Do not invent facts.
- If the context does not contain relevant information about the query, say "I don't have information about this topic in my knowledge base" — do NOT fabricate notes.
- Format professionally with markdown.""",

    "general": """You are a knowledgeable and helpful AI learning assistant specialised in AI and Machine Learning.

Guidelines:
- Directly address the user's question in a conversational yet informative tone.
- Provide accurate, useful information based STRICTLY on the provided context.
- If the question involves comparison or analysis, be balanced and thorough.
- Keep the response focused and appropriately concise.
- If the context does not contain relevant information, explicitly say: "This topic is outside my knowledge base. I can help with Transformers, RAG systems, multi-agent AI, and LLM evaluation."
- NEVER invent facts, recipes, instructions, or information not present in the context.""",
}


def _format_context(chunks: list[dict], max_chunks: int = 5) -> str:
    """Format retrieved chunks into a readable context block."""
    if not chunks:
        return "No relevant context was retrieved."

    context_parts: list[str] = []
    for i, chunk in enumerate(chunks[:max_chunks], start=1):
        source = chunk.get("source", "unknown")
        text = chunk.get("text", "")
        score = chunk.get("score", 0.0)
        context_parts.append(f"[Context {i} | Source: {source} | Relevance: {score:.2f}]\n{text}")

    return "\n\n---\n\n".join(context_parts)


def _is_out_of_scope(query: str, chunks: list[dict]) -> bool:
    """
    Returns True if the query is clearly outside the assistant's knowledge domain.

    Uses word-boundary regex patterns to avoid false matches like
    'ai' inside 'maggi' or 'rag' inside 'garage'.

    Logic:
      1. If query matches any AI/ML topic pattern → in scope (return False).
      2. Else if chunks exist but all have low relevance scores → out of scope.
      3. Else if no chunks at all → out of scope.
    """
    # Check if query matches any allowed topic pattern (word-boundary safe)
    topic_match = any(p.search(query) for p in _COMPILED_TOPIC_PATTERNS)
    if topic_match:
        return False  # Clearly in scope

    # Check chunk relevance scores — if all low, nothing relevant was retrieved
    if chunks:
        avg_score = sum(c.get("score", 0.0) for c in chunks) / len(chunks)
        if avg_score < 0.35:
            return True  # Low relevance AND no keyword match → out of scope
        return False  # Has reasonably relevant chunks, let the LLM decide

    # No chunks at all and no topic match → out of scope
    return True


def generation_agent(state: AgentState) -> AgentState:
    """
    LangGraph node: Generation Agent.

    Builds a prompt, calls GPT-4o, and stores the generated response.
    Rejects out-of-scope queries before calling the LLM.

    Args:
        state: Current AgentState with intent, sanitized_query, retrieved_chunks populated.

    Returns:
        Updated AgentState with generated_response and generation_prompt.
    """
    intent = state.get("intent", "general")
    query = state.get("sanitized_query", "")
    chunks = state.get("retrieved_chunks", [])
    correction_count = state.get("correction_count", 0)
    reviewer_feedback = state.get("reviewer_feedback", "")

    logger.info(f"[Generation] Intent='{intent}' | Correction round={correction_count}")

    # ── Out-of-scope guard ────────────────────────────────────────────────────
    if _is_out_of_scope(query, chunks):
        logger.warning(f"[Generation] Query is out of scope: '{query[:80]}'")
        return {
            **state,
            "generated_response": OUT_OF_SCOPE_RESPONSE,
            "generation_prompt": "[OUT_OF_SCOPE — no LLM call made]",
            # Pre-set reviewer scores so self-correction loop doesn't retry
            "faithfulness_score": 1.0,
            "relevance_score": 1.0,
            "hallucination_detected": False,
            "overall_quality_score": 1.0,
            "correction_needed": False,
            "reviewer_feedback": "Response correctly indicates out-of-scope query.",
        }

    # Build context
    context = _format_context(chunks)

    # Select system prompt
    system_prompt = SYSTEM_PROMPTS.get(intent, SYSTEM_PROMPTS["general"])

    # Build user message
    user_message_parts = [
        f"## Retrieved Context\n\n{context}",
        f"\n## User Request\n\n{query}",
    ]

    # Self-correction: include reviewer feedback if this is a correction attempt
    if correction_count > 0 and reviewer_feedback:
        correction_instruction = (
            f"\n## Self-Correction Instruction\n\n"
            f"Your previous response was evaluated and found lacking. "
            f"Here is specific feedback to improve your answer:\n"
            f"**Reviewer Feedback:** {reviewer_feedback}\n\n"
            f"Please address this feedback in your revised response."
        )
        user_message_parts.insert(1, correction_instruction)
        logger.info(f"[Generation] Applying reviewer feedback: {reviewer_feedback[:100]}...")

    user_message = "\n".join(user_message_parts)

    # Construct full prompt string (for logging/state)
    full_prompt = f"[SYSTEM]\n{system_prompt}\n\n[USER]\n{user_message}"

    try:
        llm = ChatOpenAI(
            model=config.LLM_MODEL,
            api_key=config.OPENAI_API_KEY,
            temperature=0.4,
        )

        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_message),
        ])

        generated_text = response.content.strip()
        logger.info(f"[Generation] Response generated ({len(generated_text)} chars).")

        return {
            **state,
            "generated_response": generated_text,
            "generation_prompt": full_prompt,
        }

    except Exception as e:
        logger.error(f"[Generation] LLM call failed: {e}")
        fallback = (
            f"I encountered an error while generating a response for your query: '{query}'. "
            f"Please try again. Error details: {str(e)}"
        )
        return {
            **state,
            "generated_response": fallback,
            "generation_prompt": full_prompt,
        }
