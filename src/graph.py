"""LangGraph workflow (R7): typed shared state, router with 4 routes (R5), tool node (R8),
RAG with a check-and-retry loop (R12 + instructor feedback) and conversation memory (R6).

    START -> contextualize -> router --regulations--> retrieve -> check_retrieval --ok-----> generate -> END
                                    |                    ^              |--low, retries<1--> rewrite_query
                                    |                    +--------------+                      (loop)
                                    |                                   +--low, retries=1--> handoff -> END
                                    |--calendar----> calendar_tool --found--> END | --none--> handoff
                                    |--multi_part--> multi_part (RunnableParallel) -> END
                                    +--out_of_scope-> out_of_scope -> END
"""
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from src import chains
from src.config import ACCEPT_SCORE, MAX_RETRIES, REJECT_SCORE, get_llm
from src.prompts import CALENDAR_TOOL_PROMPT
from src.tools import TOOLS, search_calendar, today


# ======================================================================= shared state
class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # conversation memory (kept by the checkpointer)
    question: str          # what the student typed this turn
    standalone: str        # question rewritten with the history (memory)
    route: str             # router decision
    route_reason: str
    search_query: str      # query sent to the vector store (changes in the retry loop)
    docs: list             # retrieved chunks
    best_score: float      # best cosine similarity of the retrieval
    grade: dict            # output of the retrieval check
    retries: int           # how many times we rewrote the query
    tool_result: str       # raw output of the calendar tool
    answer: str
    sources: list[str]
    trace: list[str]       # nodes visited this turn (debugging evidence)


# ======================================================================= helpers
_router = chains.build_router("few_shot")
_condense = chains.build_condense_chain()
_rag_answer = chains.build_rag_answer_chain()
_grader = chains.build_grader()
_rewriter = chains.build_rewriter()
_calendar_answer = chains.build_calendar_answer_chain()
_decomposer = chains.build_decomposer()
_tool_llm = get_llm("tool_caller").bind_tools(TOOLS)

def _trace(state: AgentState, node: str) -> list[str]:
    return state.get("trace", []) + [node]


def _history(state: AgentState, max_messages: int = 6) -> str:
    past = state.get("messages", [])[:-1][-max_messages:]  # everything except the current question
    return "\n".join(f"{'Student' if isinstance(m, HumanMessage) else 'UniDesk'}: {m.content}" for m in past)


def run_calendar(question: str) -> str:
    """LLM chooses the tool arguments; Python runs the tool. Returns the tool output."""
    msg = (CALENDAR_TOOL_PROMPT | _tool_llm).invoke({"question": question, "today": today().isoformat()})
    if msg.tool_calls:
        args = msg.tool_calls[0]["args"]
    else:  # small models sometimes answer in text instead of calling the tool -> fall back to the question
        args = {"keywords": question}
    return search_calendar.invoke(args)


def answer_calendar(question: str) -> str:
    result = run_calendar(question)
    if result == "NO_RESULTS":
        return "I could not find that event in the 2026 academic calendar."
    return _calendar_answer.invoke({"question": question, "tool_result": result, "today": today().isoformat(),
                                    "language": chains.language_instruction(question)})


def answer_regulations(question: str) -> str:
    docs, _ = chains.retrieve(question)
    answer = _rag_answer.invoke({"question": question, "context": chains.format_context(docs),
                                 "language": chains.language_instruction(question)})
    sources = "; ".join(f"{d.metadata['title']} p. {d.metadata['page']}" for d in docs)
    return f"{answer}\n(Sources: {sources})"


_parallel = chains.build_parallel_answer_chain(answer_regulations, answer_calendar)


# ======================================================================= nodes
_FOLLOW_UP_STARTS = ("y ", "¿y ", "e ", "and ", "what about", "how about", "también", "also", "ese", "esa",
                     "eso", "that", "it ", "¿y?", "entonces", "so ")


def looks_like_follow_up(question: str) -> bool:
    """Cheap heuristic: only short or 'and ...?' style messages need the history.
    (Before this, the condense LLM rewrote unrelated new questions into the previous one: see report, failure #1.)"""
    q = question.lower().strip()
    return len(q.split()) <= 5 or q.startswith(_FOLLOW_UP_STARTS)


def contextualize(state: AgentState) -> dict:
    """Memory: turn a follow-up ('and the extraordinary ones?') into a standalone question."""
    question = state["question"]
    history = _history(state)
    if history and looks_like_follow_up(question):
        standalone = _condense.invoke({"history": history, "question": question})
    else:
        standalone = question
    return {"standalone": standalone or question, "trace": _trace(state, "contextualize")}


def router(state: AgentState) -> dict:
    try:
        decision = _router.invoke({"question": state["standalone"]})
        route, reason = decision.route, decision.reason
    except Exception as exc:  # invalid JSON from the model -> safest route is the regulations search
        route, reason = "regulations", f"router error, fallback ({type(exc).__name__})"
    return {"route": route, "route_reason": reason, "search_query": state["standalone"],
            "trace": _trace(state, f"router[{route}]")}


def retrieve(state: AgentState) -> dict:
    docs, best = chains.retrieve(state["search_query"])
    return {"docs": docs, "best_score": round(best, 3), "trace": _trace(state, "retrieve")}


def check_retrieval(state: AgentState) -> dict:
    """The 'check node': is what we retrieved good enough to answer?

    Hybrid check (see report, failure #3): the 3B grader alone rejected good excerpts, and the
    similarity score alone cannot separate relevant from irrelevant questions. So:
      score >= ACCEPT_SCORE -> accept without an LLM call (fast path)
      score <  REJECT_SCORE -> reject without an LLM call
      otherwise             -> ask the LLM grader (JSON, Pydantic-validated)
    """
    best = state.get("best_score", 0.0)
    if best >= ACCEPT_SCORE:
        grade = {"relevant": True, "confidence": best, "missing": "", "by": "similarity"}
    elif best < REJECT_SCORE:
        grade = {"relevant": False, "confidence": best, "missing": "nothing similar in the regulations",
                 "by": "similarity"}
    else:
        try:
            grade = _grader.invoke({"question": state["standalone"],
                                    "context": chains.format_context(state["docs"])}).model_dump()
            grade["by"] = "llm"
        except Exception:
            grade = {"relevant": False, "confidence": 0.0, "missing": "grader returned invalid JSON", "by": "error"}
    label = "ok" if grade["relevant"] else "low"
    return {"grade": grade, "trace": _trace(state, f"check_retrieval[{label} by {grade['by']}, sim={best}]")}


def rewrite_query(state: AgentState) -> dict:
    new_query = _rewriter.invoke({
        "question": state["standalone"],
        "previous_query": state["search_query"],
        "missing": state["grade"].get("missing", ""),
    })
    return {"search_query": new_query, "retries": state.get("retries", 0) + 1,
            "trace": _trace(state, "rewrite_query")}


def generate(state: AgentState) -> dict:
    answer = _rag_answer.invoke({"question": state["standalone"], "context": chains.format_context(state["docs"]),
                                 "language": chains.language_instruction(state["question"])})
    return {"answer": answer, "sources": chains.format_sources(state["docs"]),
            "messages": [AIMessage(answer)], "trace": _trace(state, "generate")}


def calendar_tool(state: AgentState) -> dict:
    result = run_calendar(state["standalone"])
    update = {"tool_result": result, "trace": _trace(state, "calendar_tool")}
    if result != "NO_RESULTS":
        answer = _calendar_answer.invoke({"question": state["standalone"], "tool_result": result,
                                          "today": today().isoformat(),
                                          "language": chains.language_instruction(state["question"])})
        update |= {"answer": answer, "sources": ["Academic calendar 2026 (Yachay Tech)"],
                   "messages": [AIMessage(answer)]}
    return update


def multi_part(state: AgentState) -> dict:
    try:
        parts = _decomposer.invoke({"question": state["standalone"]}).parts
    except Exception:
        parts = [chains.SubQuestion(question=state["standalone"], source="regulations")]
    answer = _parallel.invoke({"question": state["standalone"], "parts": parts})
    return {"answer": answer, "sources": [f"{p.source}: {p.question}" for p in parts],
            "messages": [AIMessage(answer)], "trace": _trace(state, f"multi_part[{len(parts)} parallel]")}


def out_of_scope(state: AgentState) -> dict:
    """Fixed reply, no LLM: the LLM version sometimes started answering anyway (failure #4)."""
    if chains.is_spanish(state["question"]):
        answer = ("Solo puedo ayudarte con los reglamentos de Yachay Tech y el calendario académico 2026. "
                  "Por ejemplo: «¿Cuándo son los exámenes finales?» o «¿Qué requisitos tiene la beca por excelencia?».")
    else:
        answer = ("I can only help with Yachay Tech's regulations and the 2026 academic calendar. "
                  "For example: 'When are the final exams?' or 'What are the scholarship requirements?'.")
    return {"answer": answer, "sources": [], "messages": [AIMessage(answer)], "trace": _trace(state, "out_of_scope")}


def handoff(state: AgentState) -> dict:
    """No reliable answer: say so honestly and send the student to a human."""
    if chains.is_spanish(state["question"]):
        answer = ("No encontré información confiable sobre esto en los reglamentos ni en el calendario. "
                  "Te recomiendo consultar con la Secretaría Académica / Dirección de Servicios Académicos "
                  "de Yachay Tech (yachaytech.edu.ec).")
    else:
        answer = ("I could not find reliable information about this in the regulations or the calendar. "
                  "Please contact Yachay Tech's Academic Services office (yachaytech.edu.ec).")
    return {"answer": answer, "sources": [], "messages": [AIMessage(answer)], "trace": _trace(state, "handoff")}


# ======================================================================= conditional edges
def route_after_router(state: AgentState) -> str:
    return state["route"]


def route_after_check(state: AgentState) -> str:
    grade = state["grade"]
    if grade["relevant"]:
        return "generate"
    if state.get("retries", 0) < MAX_RETRIES:
        return "rewrite_query"  # the loop
    return "handoff"


def route_after_calendar(state: AgentState) -> str:
    return "handoff" if state["tool_result"] == "NO_RESULTS" else END


# ======================================================================= build
def build_graph(checkpointer=None):
    g = StateGraph(AgentState)
    for name, fn in [("contextualize", contextualize), ("router", router), ("retrieve", retrieve),
                     ("check_retrieval", check_retrieval), ("rewrite_query", rewrite_query),
                     ("generate", generate), ("calendar_tool", calendar_tool), ("multi_part", multi_part),
                     ("out_of_scope", out_of_scope), ("handoff", handoff)]:
        g.add_node(name, fn)

    g.add_edge(START, "contextualize")
    g.add_edge("contextualize", "router")
    g.add_conditional_edges("router", route_after_router, {
        "regulations": "retrieve", "calendar": "calendar_tool",
        "multi_part": "multi_part", "out_of_scope": "out_of_scope",
    })
    g.add_edge("retrieve", "check_retrieval")
    g.add_conditional_edges("check_retrieval", route_after_check,
                            {"generate": "generate", "rewrite_query": "rewrite_query", "handoff": "handoff"})
    g.add_edge("rewrite_query", "retrieve")  # <- loop back
    g.add_conditional_edges("calendar_tool", route_after_calendar, {"handoff": "handoff", END: END})
    for terminal in ("generate", "multi_part", "out_of_scope", "handoff"):
        g.add_edge(terminal, END)
    return g.compile(checkpointer=checkpointer if checkpointer is not None else MemorySaver())


def new_turn(question: str) -> dict:
    """Input for one turn. Per-turn fields are reset; `messages` accumulates (memory)."""
    return {"messages": [HumanMessage(question)], "question": question, "retries": 0, "trace": [],
            "docs": [], "grade": {}, "tool_result": "", "answer": "", "sources": []}


graph = build_graph()
