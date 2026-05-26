"""Quick test of out-of-scope detection logic (regex word-boundary version)."""
import re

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
_COMPILED = [re.compile(p, re.IGNORECASE) for p in ALLOWED_TOPIC_PATTERNS]

def _is_out_of_scope(query, chunks):
    topic_match = any(p.search(query) for p in _COMPILED)
    if topic_match:
        return False
    if chunks:
        avg_score = sum(c.get("score", 0.0) for c in chunks) / len(chunks)
        if avg_score < 0.35:
            return True
        return False
    return True

tests = [
    ("Explain how to make maggi?",       [{"score": 0.10}, {"score": 0.12}], True),
    ("Explain how Transformers work",    [{"score": 0.85}, {"score": 0.90}], False),
    ("Summarize RAG systems",            [{"score": 0.80}],                  False),
    ("How do I cook pasta?",             [{"score": 0.08}],                  True),
    ("What is hallucination in LLMs?",   [{"score": 0.75}],                  False),
    ("Tell me a joke",                   [],                                  True),
    ("Explain multi-agent systems",      [{"score": 0.88}],                  False),
    ("What is BM25?",                    [{"score": 0.82}],                  False),
    ("How do I bake a cake?",            [{"score": 0.05}],                  True),
]

print("Out-of-scope detection tests:")
print("-" * 60)
all_pass = True
for query, chunks, expected in tests:
    result = _is_out_of_scope(query, chunks)
    status = "PASS" if result == expected else "FAIL"
    if status == "FAIL":
        all_pass = False
    icon = "[PASS]" if status == "PASS" else "[FAIL]"
    label = "OUT-OF-SCOPE" if result else "IN-SCOPE    "
    print(f"  {icon} [{label}] \"{query[:42]}\"")

print("-" * 60)
print("All tests PASSED!" if all_pass else "Some tests FAILED -- check logic!")
