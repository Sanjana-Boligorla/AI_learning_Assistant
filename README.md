# 🎓 Smart Learning Assistant
### AI-Powered Multi-Agent System for Educational Q&A

A production-grade educational AI assistant built on a **multi-agent LangGraph architecture** with hybrid retrieval, self-correction, and comprehensive evaluation — featuring a live **Streamlit UI** that visualises every agent step in real time.

---

## Architecture Overview

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        LangGraph StateGraph                         │
│                                                                     │
│  ┌──────────────┐                                                   │
│  │  🔒 Security  │ Pattern check + LLM safety classifier            │
│  │    Agent     │                                                   │
│  └──────┬───────┘                                                   │
│         │ security_passed=False ──────────────────► [Blocked Node]  │
│         │                                                 │         │
│         ▼                                              [END]        │
│  ┌──────────────┐                                                   │
│  │  🧠 Supervisor│ Detects intent (explain/quiz/summarize/notes)     │
│  │    Agent     │ + workflow_type (sequential/reflection)           │
│  └──────┬───────┘                                                   │
│         ▼                                                           │
│  ┌──────────────┐                                                   │
│  │  🔍 Retrieval │ Hybrid Search: BM25 + Semantic + RRF Fusion      │
│  │    Agent     │ → ChromaDB (semantic) + rank-bm25 (keyword)       │
│  └──────┬───────┘                                                   │
│         ▼                                                           │
│  ┌──────────────┐                                                   │
│  │  ✍️ Generation│ Intent-specific prompts → GPT-4o                  │
│  │    Agent     │ Incorporates reviewer feedback on correction      │
│  └──────┬───────┘                                                   │
│         ▼                                                           │
│  ┌──────────────┐                                                   │
│  │  🔎 Reviewer  │ LLM-as-judge: Faithfulness + Relevance +         │
│  │    Agent     │ Hallucination → triggers self-correction loop     │
│  └──────┬───────┘                                                   │
│         │ correction_needed=True ◄─────────────────────────┘        │
│         ▼                                                           │
│  ┌──────────────┐                                                   │
│  │  📊 Evaluation│ DeepEval metrics + JSONL logging                 │
│  │    Node      │                                                   │
│  └──────┬───────┘                                                   │
│         ▼                                                           │
│  ┌──────────────┐                                                   │
│  │  ✅ Response  │ Assembles final output, confidence score,        │
│  │    Node      │ sources, follow-up topics                         │
│  └──────┬───────┘                                                   │
└─────────┼───────────────────────────────────────────────────────────┘
          ▼
    Final Response (Streamlit UI / CLI)
```

---

## Features

| Feature | Description |
|---------|-------------|
| 🤖 Multi-Agent Pipeline | 7-node LangGraph StateGraph with conditional routing |
| 🔒 Security Layer | Pattern + LLM-based injection/jailbreak detection |
| 🔍 Hybrid Search | BM25 + Semantic Search fused with Reciprocal Rank Fusion |
| 🔄 Self-Correction | Reviewer triggers regeneration loop when quality < threshold |
| 📊 Evaluation | DeepEval AnswerRelevancy + Faithfulness + Hallucination metrics |
| 🎨 Streamlit UI | Live agent workflow visualisation with colour-coded scores |
| 📜 Logging | JSONL interaction log + rich console summaries |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Agent Framework | **LangGraph** (StateGraph) |
| LLM | **GPT-4o** (`gpt-4o`) |
| Embeddings | `text-embedding-3-small` (OpenAI) |
| Vector DB | **ChromaDB** (local persistent) |
| Keyword Search | **rank-bm25** (BM25Okapi) |
| Re-ranking | Reciprocal Rank Fusion (RRF) |
| Evaluation | **DeepEval** + custom LLM-as-judge metrics |
| UI | **Streamlit** (live agent workflow) |
| CLI | Python + **rich** |
| Config | `python-dotenv` |

---

## Setup Instructions

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
# Copy the example and fill in your API key
cp .env.example .env
```

Edit `.env`:
```env
OPENAI_API_KEY=sk-your-actual-key-here
```

### 3. Ingest documents into ChromaDB

```bash
python ingest.py
```

This loads the 4 sample documents from `./data/` into ChromaDB with hybrid chunking.

### 4a. Launch the Streamlit UI (recommended)

```bash
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

### 4b. Or run the CLI

```bash
python main.py
```

---

## Project Structure

```
Learning-Assistant/
├── agents/
│   ├── security.py          ← Security + input sanitization
│   ├── supervisor.py        ← Intent detection + routing
│   ├── retrieval_agent.py   ← Hybrid search pipeline
│   ├── generation.py        ← GPT-4o response generation
│   └── reviewer.py          ← LLM-as-judge quality evaluation
├── retrieval/
│   ├── vector_store.py      ← ChromaDB + OpenAI embeddings
│   ├── hybrid_search.py     ← Semantic + BM25 + RRF fusion
│   └── reranker.py          ← Reciprocal Rank Fusion algorithm
├── evaluation/
│   ├── deepeval_metrics.py  ← DeepEval integration
│   └── logger.py            ← JSONL logging + rich console
├── workflow/
│   └── graph.py             ← LangGraph StateGraph definition
├── memory/
│   └── state.py             ← AgentState TypedDict schema
├── data/
│   ├── transformers.txt
│   ├── multi_agent_systems.txt
│   ├── rag_systems.txt
│   └── llm_evaluation.txt
├── app.py                   ← Streamlit UI (primary interface)
├── main.py                  ← CLI entry point (fallback)
├── ingest.py                ← Document ingestion script
├── config.py                ← Central configuration
└── requirements.txt
```

---

## Example Queries

| Query | Intent | What you get |
|-------|--------|-------------|
| "Explain how Transformers work" | `explain` | Detailed explanation with examples |
| "Summarize RAG systems" | `summarize` | Bullet-point summary + key takeaways |
| "Quiz me on LLM evaluation" | `quiz` | 4 MCQs with answers and explanations |
| "Create study notes on multi-agent AI" | `notes` | Structured notes with glossary |
| "What is Reciprocal Rank Fusion?" | `general` | Conversational answer |
| "How does self-attention work?" | `explain` | Step-by-step with formula breakdown |

---

## Agent Descriptions

| Agent | Role | Key Output |
|-------|------|-----------|
| **Security Agent** | Validates input against injection patterns and LLM safety check | `security_passed`, `sanitized_query` |
| **Supervisor Agent** | Classifies intent and determines workflow complexity | `intent`, `workflow_type` |
| **Retrieval Agent** | Runs hybrid BM25+semantic search, applies RRF fusion | `retrieved_chunks`, `retrieval_method` |
| **Generation Agent** | Builds intent-specific prompt, calls GPT-4o | `generated_response`, `generation_prompt` |
| **Reviewer Agent** | LLM-as-judge scoring + self-correction decision | `faithfulness_score`, `relevance_score`, `correction_needed` |
| **Evaluation Node** | DeepEval metrics + JSONL interaction logging | `deepeval_scores`, `evaluation_passed` |
| **Response Node** | Assembles final output with confidence + follow-ups | `final_response`, `confidence_score`, `sources` |

---

## Evaluation Metrics

| Metric | Formula | Threshold |
|--------|---------|-----------|
| **Faithfulness** | Fraction of claims grounded in retrieved context | ≥ 0.6 |
| **Relevance** | How directly the response addresses the query | ≥ 0.6 |
| **Hallucination** | Boolean — did the model invent facts? | False |
| **Overall Quality** | `(faithfulness × 0.4) + (relevance × 0.4) + (0.2 if no hallucination)` | ≥ 0.6 |
| **Confidence Score** | `(overall_quality × 0.6) + (deepeval_avg × 0.4)` | — |
| **DeepEval Answer Relevancy** | Statement-level relevancy scoring | ≥ 0.6 |
| **DeepEval Faithfulness** | Claim-level entailment checking | ≥ 0.6 |
| **DeepEval Hallucination** | Unsupported claim detection | ≥ 0.6 |

---

## Self-Correction Loop

The reviewer agent triggers a regeneration loop when:
- `overall_quality_score < 0.6` (configurable via `MIN_QUALITY_SCORE`)
- `correction_count < 2` (configurable via `MAX_CORRECTION_RETRIES`)

The reviewer's feedback is injected into the generation prompt so GPT-4o can self-correct.

---

## Logs

All interactions are appended to `./logs/interactions.jsonl`:

```json
{
  "timestamp": "2026-05-26T10:30:00Z",
  "query": "Explain Transformers",
  "intent": "explain",
  "faithfulness_score": 0.88,
  "relevance_score": 0.92,
  "hallucination_detected": false,
  "overall_quality_score": 0.82,
  "deepeval_scores": {"answer_relevancy": 0.91, "faithfulness": 0.87, "hallucination": 1.0, "passed": true},
  "correction_count": 0,
  "evaluation_passed": true,
  "response_length": 1842
}
```

---

## Configuration

All settings in `.env` (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | **Required** |
| `LLM_MODEL` | `gpt-4o` | LLM model |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | ChromaDB storage path |
| `TOP_K_RETRIEVAL` | `5` | Chunks to retrieve |
| `HYBRID_ALPHA` | `0.5` | BM25/semantic blend (0=BM25, 1=semantic) |
| `MIN_QUALITY_SCORE` | `0.6` | Self-correction threshold |
| `MAX_CORRECTION_RETRIES` | `2` | Max self-correction loops |
