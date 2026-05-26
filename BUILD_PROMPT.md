# AI Multi-Agent Smart Learning Assistant — Build Prompt

## Context

You are an AI engineer completing a **coding assessment**. The project is an **AI-powered Smart Learning Assistant** built using a **Multi-Agent Architecture** with LangGraph. The project folder already exists at the working directory.

The following files have **already been created** — do NOT recreate them:

```
config.py
requirements.txt
.env.example
memory/__init__.py
memory/state.py
agents/__init__.py
agents/security.py
retrieval/__init__.py
```

Your job is to build **everything else** listed below, then verify the full system runs end-to-end.

---

## Grading Criteria (build to maximise all of these)

| Criteria                        | Weight |
|---------------------------------|--------|
| Multi-Agent Workflow Design     | 30%    |
| Evaluation System Integration   | 25%    |
| Security & Guardrails           | 20%    |
| Retrieval Enhancements          | 15%    |
| Innovation & Scalability        | 10%    |

---

## Tech Stack (strictly follow this)

| Layer               | Technology                              |
|---------------------|-----------------------------------------|
| Agent Framework     | **LangGraph**                           |
| LLM                 | **OpenAI GPT-4o** (`gpt-4o`)           |
| Embeddings          | `text-embedding-3-small` (OpenAI)       |
| Vector DB           | **ChromaDB** (local persistent)         |
| Keyword Search      | **rank-bm25** (BM25)                    |
| Evaluation          | **DeepEval** + custom metrics           |
| CLI                 | Python + **rich** (pretty output)       |
| Config              | `python-dotenv`                         |

---

## Project File Structure to Build

```
Learning-Assistant/
│
├── retrieval/
│   ├── vector_store.py       ← ChromaDB setup, ingest, embed & store docs
│   ├── hybrid_search.py      ← Semantic + BM25 hybrid search with RRF fusion
│   └── reranker.py           ← Reciprocal Rank Fusion (RRF) re-ranking
│
├── agents/
│   ├── supervisor.py         ← Supervisor/Planner agent (intent detection + routing)
│   ├── retrieval_agent.py    ← Retrieval agent (calls hybrid search pipeline)
│   ├── generation.py         ← Generation agent (explains, summarizes, quizzes)
│   └── reviewer.py           ← Reviewer agent (faithfulness, relevance, hallucination)
│
├── evaluation/
│   ├── __init__.py
│   ├── deepeval_metrics.py   ← DeepEval faithfulness, relevance, hallucination metrics
│   └── logger.py             ← Logs scores, traces, analytics to ./logs/
│
├── workflow/
│   ├── __init__.py
│   └── graph.py              ← LangGraph StateGraph: nodes, edges, conditional routing
│
├── data/
│   ├── transformers.txt      ← Sample doc: Transformer architecture
│   ├── multi_agent_systems.txt ← Sample doc: Multi-agent AI systems
│   ├── rag_systems.txt       ← Sample doc: RAG (Retrieval-Augmented Generation)
│   └── llm_evaluation.txt    ← Sample doc: LLM evaluation techniques
│
├── ingest.py                 ← Script to load data/ docs into ChromaDB
├── main.py                   ← CLI entry point (rich-formatted interactive loop)
└── README.md                 ← Setup + usage instructions
```

---

## Detailed Implementation Instructions

### 1. `retrieval/vector_store.py`

- Use `chromadb` with `PersistentClient` pointing to `config.CHROMA_PERSIST_DIR`
- Use OpenAI `text-embedding-3-small` for embeddings via `langchain_openai.OpenAIEmbeddings`
- Expose these functions:
  - `get_collection()` → returns the ChromaDB collection
  - `ingest_documents(docs: list[dict])` → takes `[{text, source, metadata}]`, embeds and stores
  - `semantic_search(query: str, top_k: int) → list[dict]` → returns `[{text, source, score, metadata}]`
- Each stored document must have metadata: `source`, `topic`, `difficulty` (default "intermediate"), `tags`

---

### 2. `retrieval/reranker.py`

Implement **Reciprocal Rank Fusion (RRF)**:

```
RRF_score(doc) = Σ  1 / (k + rank_i)     where k=60
```

- Function: `reciprocal_rank_fusion(result_lists: list[list[dict]], top_k: int) → list[dict]`
- Each result list is a ranked list of `{text, source, score, metadata}` dicts
- Merge ranks from multiple result lists using the RRF formula
- Return the top_k highest-scoring documents

---

### 3. `retrieval/hybrid_search.py`

Implement hybrid search combining **semantic + BM25**, fused with RRF:

- Class: `HybridSearcher`
  - `__init__(collection_name)`: loads ChromaDB collection, builds BM25 index from stored docs
  - `bm25_search(query, top_k) → list[dict]`: keyword search using `rank_bm25.BM25Okapi`
  - `semantic_search(query, top_k) → list[dict]`: vector similarity via ChromaDB
  - `search(query, top_k, alpha) → list[dict]`: runs both, fuses with RRF, returns top_k
  - `filter_by_metadata(results, filters: dict) → list[dict]`: filter by topic/difficulty/tags

`alpha` controls the blend: `0` = pure BM25, `1` = pure semantic, `0.5` = balanced.

---

### 4. `agents/supervisor.py`

LangGraph node function: `supervisor_agent(state: AgentState) → AgentState`

Responsibilities:
- Detect **intent** from `state["sanitized_query"]` using an LLM call
- Valid intents: `explain`, `summarize`, `quiz`, `notes`, `general`
- Detect **workflow_type**: use `"reflection"` for complex queries (explain, summarize); `"sequential"` otherwise
- Populate `state["intent"]` and `state["workflow_type"]`

Use a structured JSON response from the LLM:
```json
{"intent": "explain", "workflow_type": "reflection"}
```

---

### 5. `agents/retrieval_agent.py`

LangGraph node function: `retrieval_agent(state: AgentState) → AgentState`

Responsibilities:
- Instantiate `HybridSearcher`
- Run `search(state["sanitized_query"], top_k=config.TOP_K_RETRIEVAL, alpha=config.HYBRID_ALPHA)`
- Apply metadata filters if any can be inferred from the query (e.g. topic)
- Populate `state["retrieved_chunks"]` and `state["retrieval_method"] = "hybrid+rrf"`

---

### 6. `agents/generation.py`

LangGraph node function: `generation_agent(state: AgentState) → AgentState`

Responsibilities:
- Build a prompt using `state["intent"]`, `state["sanitized_query"]`, and `state["retrieved_chunks"]`
- Use different prompt templates per intent:
  - `explain` → clear explanation with examples
  - `summarize` → concise bullet-point summary with key takeaways
  - `quiz` → 3–5 multiple choice questions with answers
  - `notes` → structured study notes with headings and definitions
  - `general` → helpful conversational response
- If `state["correction_count"] > 0`, include `state["reviewer_feedback"]` in the prompt so the model self-corrects
- Call GPT-4o and store result in `state["generated_response"]`
- Also store the full prompt used in `state["generation_prompt"]`

---

### 7. `agents/reviewer.py`

LangGraph node function: `reviewer_agent(state: AgentState) → AgentState`

Responsibilities:
- Evaluate `state["generated_response"]` against `state["retrieved_chunks"]` and `state["sanitized_query"]`
- Use **LLM-as-judge** to score:

  **Faithfulness** (0–1): Is the answer grounded in the retrieved context? Penalise any claim not in context.

  **Relevance** (0–1): Does the response directly address the user's query?

  **Hallucination** (bool): Did the model invent facts not present in context?

- Compute: `overall_quality_score = (faithfulness * 0.4) + (relevance * 0.4) + (0.2 if not hallucination else 0.0)`
- Set `correction_needed = overall_quality_score < config.MIN_QUALITY_SCORE and state["correction_count"] < config.MAX_CORRECTION_RETRIES`
- Populate: `faithfulness_score`, `relevance_score`, `hallucination_detected`, `overall_quality_score`, `reviewer_feedback`, `correction_needed`
- `reviewer_feedback` should be a specific, actionable instruction to improve the response

Use a structured LLM response:
```json
{
  "faithfulness": 0.85,
  "relevance": 0.9,
  "hallucination": false,
  "feedback": "The answer is accurate but could cite more specific details from the context."
}
```

---

### 8. `evaluation/deepeval_metrics.py`

- Function: `run_deepeval(state: AgentState) → dict`
- Use DeepEval's `AnswerRelevancyMetric`, `FaithfulnessMetric`, `HallucinationMetric`
- Build a `LLMTestCase` from: `input=query`, `actual_output=response`, `retrieval_context=chunks`
- Run `evaluate([test_case], [metrics])`
- Return a dict: `{"answer_relevancy": score, "faithfulness": score, "hallucination": score, "passed": bool}`
- `passed = True` if all metric scores ≥ threshold (0.6)

> Note: DeepEval uses `OPENAI_API_KEY` automatically. No extra setup needed.

---

### 9. `evaluation/logger.py`

- Function: `log_interaction(state: AgentState) → None`
- Writes a JSON entry to `./logs/interactions.jsonl` (one JSON object per line)
- Each entry includes:
  - `timestamp`, `query`, `intent`, `retrieval_method`
  - `faithfulness_score`, `relevance_score`, `hallucination_detected`, `overall_quality_score`
  - `deepeval_scores`, `correction_count`, `evaluation_passed`
  - `response_length` (character count of final_response)
- Also pretty-prints a summary to console using `rich`

---

### 10. `workflow/graph.py`

Build the full **LangGraph StateGraph**. This is the most important file.

```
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
[response_node]     (builds final_response, confidence_score, sources, follow_up_topics)
   │
   ▼
[END]
```

Implementation details:
- Use `StateGraph(AgentState)`
- `add_node` for each agent function
- `add_conditional_edges` from `security_node` based on `security_passed`
- `add_conditional_edges` from `reviewer_node` based on `correction_needed`
- The `blocked_node` sets `final_response` to a safe, user-friendly rejection message
- The `response_node` assembles the final output dict and populates `sources` (unique source filenames from chunks) and `follow_up_topics` (3 suggested next questions from LLM)
- Compile with `graph.compile()` and export as `app = graph.compile()`

---

### 11. `ingest.py`

Standalone script to load all `.txt` and `.pdf` files from the `./data/` folder into ChromaDB.

```python
# Usage: python ingest.py
```

- Read each file in `./data/`
- Chunk text into ~500-character overlapping segments (overlap: 50 chars)
- Assign metadata: `source=filename`, `topic=<inferred from filename>`, `difficulty="intermediate"`
- Call `ingest_documents(chunks)`
- Print progress with `rich`

---

### 12. `data/` — Sample Documents

Create 4 plain-text files (each ~300–500 words) covering these topics:

- `transformers.txt` — Transformer architecture, attention mechanisms, BERT, GPT
- `multi_agent_systems.txt` — Multi-agent AI, orchestration, agent roles, LangGraph, CrewAI
- `rag_systems.txt` — RAG pipeline, embeddings, vector databases, chunking strategies, hybrid search
- `llm_evaluation.txt` — LLM evaluation methods, RAGAS, DeepEval, faithfulness, hallucination detection

---

### 13. `main.py` — CLI Entry Point

Interactive CLI loop using `rich`:

```
python main.py
```

Flow:
1. Validate config (check API key)
2. Check if ChromaDB has documents; if not, auto-run `ingest.py`
3. Display a welcome banner with `rich.panel`
4. Loop:
   - Prompt user for input
   - If input is `exit` or `quit`, break
   - Run `app.invoke(initial_state)`
   - If `security_passed=False`, print a red warning panel
   - Else print the full response in a styled rich panel showing:
     - Response text
     - Confidence score (colour-coded: green ≥ 0.8, yellow ≥ 0.6, red < 0.6)
     - Faithfulness / Relevance scores
     - Hallucination status
     - Sources used
     - Suggested follow-up topics
     - Correction iterations (if any)

---

### 14. `README.md`

Include:
- Project overview (2–3 sentences)
- Architecture diagram (ASCII)
- Setup instructions:
  1. `pip install -r requirements.txt`
  2. Copy `.env.example` → `.env`, add `OPENAI_API_KEY`
  3. `python ingest.py`
  4. `python main.py`
- Example queries table
- Agent descriptions table
- Evaluation metrics explanation
- Tech stack table

---

## State Flow Summary

```
user_query
  → [security] → sanitized_query, security_passed
  → [supervisor] → intent, workflow_type
  → [retrieval] → retrieved_chunks, retrieval_method
  → [generation] → generated_response, generation_prompt
  → [reviewer] → faithfulness_score, relevance_score, hallucination_detected,
                  overall_quality_score, correction_needed, reviewer_feedback
  ↑___________↓  (self-correction loop if correction_needed=True)
  → [evaluation] → deepeval_scores, evaluation_passed
  → [response] → final_response, confidence_score, sources, follow_up_topics
```

---

## Key Constraints

- **Do not use `asyncio`** — keep everything synchronous for simplicity
- **All agents are pure functions**: `fn(state: AgentState) → AgentState` (return a new dict, do not mutate)
- **Every file must have a module-level docstring** explaining its purpose
- **Use `logging`** (not `print`) inside agents; use `rich` only in `main.py` and `logger.py`
- **Handle exceptions gracefully** — if an agent fails, log the error and return a safe fallback state
- **Do not hardcode the API key** anywhere — always read from `config.OPENAI_API_KEY`
- After building all files, run `python ingest.py` and `python main.py` with a test query to verify the full pipeline works

---

## Definition of Done

- [ ] All files listed above exist and are fully implemented
- [ ] `python ingest.py` runs without errors and loads documents into ChromaDB
- [ ] `python main.py` launches, accepts a query like `"Explain Transformers in simple words"`, and returns a structured response with scores
- [ ] The self-correction loop triggers correctly when quality score is below threshold
- [ ] DeepEval metrics are computed and logged to `./logs/interactions.jsonl`
- [ ] Security layer blocks prompt injection attempts
- [ ] `README.md` is complete and accurate
