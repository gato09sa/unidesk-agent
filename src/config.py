"""Central configuration: paths, models and per-node inference parameters (R10, R11).

Every LLM in the project is created through `get_llm(node)`, so the model and the
temperature / top-p / top-k used by each graph node are defined in ONE place.
"""
import os
from pathlib import Path

from langchain_ollama import ChatOllama, OllamaEmbeddings

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CHROMA_DIR = DATA_DIR / "chroma"
CALENDAR_CSV = DATA_DIR / "calendar_2026.csv"
COLLECTION = "yachay_regulations"

# ---------------------------------------------------------------- models (R10: open weights via Ollama)
ROUTER_MODEL = os.getenv("UNIDESK_ROUTER_MODEL", "qwen2.5:3b")  # instructor: 1B is too weak as router
GEN_MODEL = os.getenv("UNIDESK_GEN_MODEL", "qwen2.5:3b")
EMBED_MODEL = os.getenv("UNIDESK_EMBED_MODEL", "embeddinggemma")

# ---------------------------------------------------------------- inference presets (R11, experiment E1)
PRESETS = {
    # classification, extraction, JSON, tool arguments: we want the same answer every time
    "deterministic": {"temperature": 0.1, "top_p": 0.9, "top_k": 20},
    # explanations to the student: a bit of fluency, still grounded in the context
    "balanced": {"temperature": 0.6, "top_p": 0.9, "top_k": 40},
    # only used in E1 to show why we do NOT use it for factual answers
    "creative": {"temperature": 1.0, "top_p": 0.95, "top_k": 100},
}

# Which preset each node uses (justification goes in the report, section IV).
NODE_PARAMS = {
    "router": "deterministic",      # a label must not change between runs
    "condense": "deterministic",    # rewriting a follow-up into a standalone question
    "grader": "deterministic",      # JSON yes/no relevance judgement
    "decompose": "deterministic",   # JSON list of sub-questions
    "tool_caller": "deterministic", # tool arguments must be exact
    "rewriter": "balanced",         # needs some variety to find different wording
    "generator": "balanced",        # final answer for the student
}

# ---------------------------------------------------------------- retrieval / loop
RETRIEVAL_K = 4
ACCEPT_SCORE = 0.50  # cosine similarity above which retrieval is trusted without the LLM grader (calibrated on the test set)
REJECT_SCORE = 0.35  # below this nothing in the corpus is about the question (calibrated on eval/test_cases.json)
MAX_RETRIES = 1  # instructor feedback: rewrite + retrieve ONCE more before handing off


def get_llm(node: str, model: str | None = None, preset: str | None = None, **overrides) -> ChatOllama:
    """Return a ChatOllama configured for a given graph node."""
    params = dict(PRESETS[preset or NODE_PARAMS[node]])
    params.update(overrides)
    default_model = ROUTER_MODEL if node == "router" else GEN_MODEL
    return ChatOllama(model=model or default_model, num_ctx=4096, **params)


def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=EMBED_MODEL)
