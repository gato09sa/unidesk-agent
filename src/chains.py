"""LangChain components: structured outputs (R9), sequential chains (R3), parallel chain (R4),
router chain (R5) and the retriever (R12). The LangGraph nodes in graph.py call these.
"""
from typing import Literal

from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel
from pydantic import BaseModel, Field

from src import prompts
from src.config import CHROMA_DIR, COLLECTION, RETRIEVAL_K, get_embeddings, get_llm

Route = Literal["regulations", "calendar", "multi_part", "out_of_scope"]


# ======================================================================= Pydantic schemas (R9)
class RouteDecision(BaseModel):
    route: Route
    reason: str = Field(description="short justification")


class RouteDecisionCoT(RouteDecision):
    steps: str = Field(default="", description="step-by-step reasoning")


class RetrievalGrade(BaseModel):
    relevant: bool
    confidence: float = Field(ge=0.0, le=1.0)
    missing: str = ""


class SubQuestion(BaseModel):
    question: str
    source: Literal["regulations", "calendar"]


class Decomposition(BaseModel):
    parts: list[SubQuestion] = Field(min_length=1, max_length=3)


# ======================================================================= router (R2, R5)
def build_router(strategy: str = "few_shot", model: str | None = None, preset: str | None = None):
    """prompt | llm(JSON schema) -> validated RouteDecision. `strategy` and `model` are varied in E1/E2."""
    schema = RouteDecisionCoT if strategy == "cot" else RouteDecision
    llm = get_llm("router", model=model, preset=preset).with_structured_output(schema, method="json_schema")
    return prompts.ROUTER_PROMPTS[strategy] | llm


# ======================================================================= sequential chains (R3)
def build_condense_chain():
    return prompts.CONDENSE_PROMPT | get_llm("condense") | StrOutputParser() | (lambda s: s.strip().strip('"'))


def build_rag_answer_chain(preset: str | None = None):
    return prompts.RAG_ANSWER_PROMPT | get_llm("generator", preset=preset) | StrOutputParser()


def build_grader():
    return prompts.GRADER_PROMPT | get_llm("grader").with_structured_output(RetrievalGrade, method="json_schema")


def build_rewriter():
    return prompts.REWRITE_PROMPT | get_llm("rewriter") | StrOutputParser() | (lambda s: s.strip().splitlines()[0])


def build_calendar_answer_chain():
    return prompts.CALENDAR_ANSWER_PROMPT | get_llm("generator") | StrOutputParser()


def build_decomposer():
    return prompts.DECOMPOSE_PROMPT | get_llm("decompose").with_structured_output(Decomposition, method="json_schema")


# ======================================================================= language
_SPANISH_HINTS = {"que", "qué", "cuando", "cuándo", "como", "cómo", "puedo", "el", "la", "los", "las",
                  "de", "para", "por", "una", "un", "es", "mi", "si", "hay", "cuántos", "cuanto", "días"}


def is_spanish(text: str) -> bool:
    words = text.lower().replace("¿", " ").replace("?", " ").split()
    return "¿" in text or sum(w in _SPANISH_HINTS for w in words) >= 2


def language_instruction(text: str) -> str:
    """Explicit instruction: the 3B model often answered in Spanish (the excerpts' language) to English questions."""
    return "Responde en español." if is_spanish(text) else "Answer in English (translate the facts from the Spanish excerpts)."


# ======================================================================= retriever (R12, vector memory R6)
_store = None


def get_store() -> Chroma:
    global _store
    if _store is None:
        _store = Chroma(collection_name=COLLECTION, embedding_function=get_embeddings(),
                        persist_directory=str(CHROMA_DIR))
    return _store


def retrieve(query: str, k: int = RETRIEVAL_K):
    """Return (documents, best_similarity)."""
    results = get_store().similarity_search_with_relevance_scores(query, k=k)
    docs = [d for d, _ in results]
    best = max((s for _, s in results), default=0.0)
    return docs, best


def format_context(docs, max_chars: int | None = None) -> str:
    return "\n\n".join(
        f"[{i}] ({d.metadata['title']}, p. {d.metadata['page']}) {d.page_content[:max_chars]}"
        for i, d in enumerate(docs, start=1)
    )


def format_sources(docs) -> list[str]:
    return [f"[{i}] {d.metadata['title']}, p. {d.metadata['page']}" for i, d in enumerate(docs, start=1)]


# ======================================================================= parallel chain (R4)
def build_parallel_answer_chain(answer_regulations, answer_calendar):
    """Answer two sub-questions at the same time with RunnableParallel, then merge them.

    Input: {"question": original, "parts": [SubQuestion, SubQuestion]}
    """
    def branch(index: int):
        def run(inp):
            parts = inp["parts"]
            if index >= len(parts):
                return "(no second part)"
            part = parts[index]
            fn = answer_regulations if part.source == "regulations" else answer_calendar
            return fn(part.question)
        return RunnableLambda(run)

    parallel = RunnableParallel(
        answer_a=branch(0),
        answer_b=branch(1),
        question=lambda inp: inp["question"],
        language=lambda inp: language_instruction(inp["question"]),
    )
    synthesize = prompts.SYNTHESIZE_PROMPT | get_llm("generator") | StrOutputParser()
    return parallel | synthesize
