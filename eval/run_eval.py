"""Experiments E1–E3 on the fixed test set (eval/test_cases.json).

    python -m eval.run_eval agent     # E3a: full LangGraph agent on every case (+ memory conversations)
    python -m eval.run_eval baseline  # E3b: simple RAG chain (retrieve -> answer), no router / tools / loop
    python -m eval.run_eval e1        # E1: router with 3 inference presets x 3 repeated runs
    python -m eval.run_eval e2        # E2: router zero-shot vs few-shot vs CoT, Qwen2.5 3B vs Gemma 3 1B
    python -m eval.run_eval rescore   # re-grade saved E3 answers with the current scoring rules

Results are saved as JSON + a Markdown table in eval/results/.
"""
import json
import os
import statistics
import sys
import time
import unicodedata
import uuid
from collections import Counter
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "test_cases.json").read_text(encoding="utf-8"))
os.environ.setdefault("UNIDESK_TODAY", SPEC["today"])  # must be set before importing src.tools
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

from src import chains  # noqa: E402

HANDOFF_MARKERS = ["no encontr", "could not find", "couldn't find", "not find", "no se encontr", "no tengo informaci"]
REFUSAL_MARKERS = HANDOFF_MARKERS + ["solo puedo ayudarte", "i can only help"]


# ======================================================================= helpers
class LLMCallCounter(BaseCallbackHandler):
    def __init__(self):
        self.calls = 0

    def on_chat_model_start(self, *args, **kwargs):
        self.calls += 1

    def on_llm_start(self, *args, **kwargs):
        self.calls += 1


def route_matches(route, case) -> bool:
    """A case may accept several routes (e.g. the cafeteria question: out_of_scope OR regulations->handoff)."""
    return route == case["route"] or route in case.get("also_ok_routes", [])


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text).lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def content_ok(answer: str, must_include, expect_handoff=False, expect_refusal=False) -> bool:
    a = norm(answer)
    if expect_refusal:  # out-of-scope: the system must decline, not answer (a poem is a failure)
        return any(m in a for m in REFUSAL_MARKERS)
    is_handoff = any(m in a for m in HANDOFF_MARKERS)
    if expect_handoff:
        return is_handoff
    if is_handoff and must_include:
        return False  # "no encontré" must not pass just because it contains the keyword "no"
    return all(any(norm(k) in a for k in group) for group in must_include)


def score(answer: str, case: dict) -> bool:
    return content_ok(answer, case["must_include"], case.get("expect_handoff", False),
                      expect_refusal=case["route"] == "out_of_scope")


def rescore():
    """Re-grade the saved answers with the current scoring rules (no LLM calls)."""
    cases = {c["id"]: c for c in SPEC["cases"]}
    for name, title in [("e3_agent", "LangGraph agent"), ("e3_baseline", "Baseline RAG chain")]:
        rows = json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))
        for r in rows:
            if r["id"] in cases:
                r["content_ok"] = score(r["answer"], cases[r["id"]])
        save(name, rows, summary_table(title, rows))


def save(name: str, rows: list[dict], table: str):
    (RESULTS / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / f"{name}.md").write_text(table, encoding="utf-8")
    print("\n" + table)
    print(f"saved -> eval/results/{name}.json / .md")


# ======================================================================= E3a: full agent
def run_agent():
    from src.graph import graph, new_turn

    rows = []
    for case in SPEC["cases"]:
        counter = LLMCallCounter()
        t0 = time.time()
        state = graph.invoke(new_turn(case["question"]),
                             config={"configurable": {"thread_id": str(uuid.uuid4())}, "callbacks": [counter]})
        rows.append({
            "id": case["id"], "question": case["question"], "expected_route": case["route"],
            "route": state.get("route"), "route_ok": route_matches(state.get("route"), case),
            "content_ok": score(state["answer"], case),
            "llm_calls": counter.calls, "latency_s": round(time.time() - t0, 1),
            "trace": " -> ".join(state["trace"]), "answer": state["answer"],
        })
        r = rows[-1]
        print(f"{r['id']}: route={r['route']} ok={r['route_ok']}/{r['content_ok']} "
              f"calls={r['llm_calls']} {r['latency_s']}s | {r['trace']}")

    for conv in SPEC.get("conversations", []):
        thread = {"configurable": {"thread_id": str(uuid.uuid4())}}
        counter = LLMCallCounter()
        t0 = time.time()
        for turn in conv["turns"]:
            state = graph.invoke(new_turn(turn), config={**thread, "callbacks": [counter]})
        rows.append({
            "id": conv["id"], "question": " || ".join(conv["turns"]), "expected_route": conv["route_last"],
            "route": state.get("route"), "route_ok": state.get("route") == conv["route_last"],
            "content_ok": content_ok(state["answer"], conv["must_include_last"]),
            "llm_calls": counter.calls, "latency_s": round(time.time() - t0, 1),
            "trace": " -> ".join(state["trace"]), "standalone": state.get("standalone"), "answer": state["answer"],
        })
        print(f"{conv['id']}: standalone={state.get('standalone')!r} ok={rows[-1]['route_ok']}/{rows[-1]['content_ok']}")

    save("e3_agent", rows, summary_table("LangGraph agent", rows))


# ======================================================================= E3b: baseline
def run_baseline():
    """Single sequential chain: retrieve -> RAG answer. No router, no tools, no retry loop, no memory."""
    rag = chains.build_rag_answer_chain()
    rows = []
    for case in SPEC["cases"]:
        counter = LLMCallCounter()
        t0 = time.time()
        docs, _ = chains.retrieve(case["question"])
        answer = rag.invoke({"question": case["question"], "context": chains.format_context(docs),
                             "language": chains.language_instruction(case["question"])},
                            config={"callbacks": [counter]})
        rows.append({
            "id": case["id"], "question": case["question"], "expected_route": case["route"],
            "content_ok": score(answer, case),
            "llm_calls": counter.calls, "latency_s": round(time.time() - t0, 1), "answer": answer,
        })
        print(f"{case['id']}: ok={rows[-1]['content_ok']} {rows[-1]['latency_s']}s")
    save("e3_baseline", rows, summary_table("Baseline RAG chain", rows))


def summary_table(name: str, rows: list[dict]) -> str:
    by_route: dict[str, list] = {}
    for r in rows:
        by_route.setdefault(r["expected_route"], []).append(r)
    lines = [f"### {name}", "", "| Route | n | Route acc. | Success | Avg LLM calls | Avg latency (s) |",
             "|---|---|---|---|---|---|"]
    for route, rs in list(by_route.items()) + [("**all**", rows)]:
        racc = f"{sum(r.get('route_ok', False) for r in rs) / len(rs):.0%}" if "route_ok" in rs[0] else "n/a"
        succ = sum(r["content_ok"] and r.get("route_ok", True) for r in rs) / len(rs)
        lines.append(f"| {route} | {len(rs)} | {racc} | {succ:.0%} | "
                     f"{statistics.mean(r['llm_calls'] for r in rs):.1f} | "
                     f"{statistics.mean(r['latency_s'] for r in rs):.1f} |")
    return "\n".join(lines) + "\n"


# ======================================================================= E1 / E2: router experiments
def eval_router(strategy: str, model: str | None, preset: str | None, runs: int = 1):
    router = chains.build_router(strategy, model=model, preset=preset)
    preds, latencies = [], []
    for case in SPEC["cases"]:
        case_preds = []
        for _ in range(runs):
            t0 = time.time()
            try:
                case_preds.append(router.invoke({"question": case["question"]}).route)
            except Exception:
                case_preds.append("INVALID")
            latencies.append(time.time() - t0)
        preds.append(case_preds)
    gold = [c["route"] for c in SPEC["cases"]]
    ok = [[route_matches(x, c) for x in p] for p, c in zip(preds, SPEC["cases"])]
    acc_per_run = [sum(o[i] for o in ok) / len(ok) for i in range(runs)]
    consistent = sum(len(set(p)) == 1 for p in preds) / len(preds)
    invalid = sum(x == "INVALID" for p in preds for x in p)
    return {"strategy": strategy, "model": model or "qwen2.5:3b", "preset": preset or "deterministic",
            "acc_mean": statistics.mean(acc_per_run), "acc_runs": acc_per_run, "consistency": consistent,
            "invalid_json": invalid, "avg_latency_s": statistics.mean(latencies), "predictions": preds}


def run_e1():
    rows = []
    for preset in ["deterministic", "balanced", "creative"]:
        r = eval_router("few_shot", None, preset, runs=3)
        rows.append(r)
        print(f"{preset}: acc={r['acc_mean']:.0%} consistency={r['consistency']:.0%} invalid={r['invalid_json']}")
    table = ["### E1 – Router (few-shot, Qwen2.5 3B), 3 runs per configuration", "",
             "| Config | T / top-p / top-k | Accuracy (mean of 3) | Accuracy per run | Consistent cases | Invalid JSON | Avg latency (s) |",
             "|---|---|---|---|---|---|---|"]
    from src.config import PRESETS
    for r in rows:
        p = PRESETS[r["preset"]]
        table.append(f"| {r['preset']} | {p['temperature']} / {p['top_p']} / {p['top_k']} | {r['acc_mean']:.0%} | "
                     f"{', '.join(f'{a:.0%}' for a in r['acc_runs'])} | {r['consistency']:.0%} | "
                     f"{r['invalid_json']} | {r['avg_latency_s']:.1f} |")
    save("e1_parameters", rows, "\n".join(table) + "\n")


def run_e2():
    rows = []
    for model in ["qwen2.5:3b", "gemma3:1b"]:
        for strategy in ["zero_shot", "few_shot", "cot"]:
            r = eval_router(strategy, model, "deterministic", runs=1)
            r["confusions"] = Counter(f"{c['route']}->{p[0]}" for c, p in zip(SPEC["cases"], r["predictions"]) if not route_matches(p[0], c))
            rows.append(r)
            print(f"{model} {strategy}: acc={r['acc_mean']:.0%} latency={r['avg_latency_s']:.1f}s")
    table = ["### E2 – Prompting strategies for the router (deterministic preset)", "",
             "| Model | Strategy | Accuracy | Invalid JSON | Avg latency (s) | Main confusions |", "|---|---|---|---|---|---|"]
    for r in rows:
        conf = ", ".join(f"{k} ({v})" for k, v in r["confusions"].most_common(3)) or "-"
        table.append(f"| {r['model']} | {r['strategy']} | {r['acc_mean']:.0%} | {r['invalid_json']} | "
                     f"{r['avg_latency_s']:.1f} | {conf} |")
    save("e2_prompting", rows, "\n".join(table) + "\n")


if __name__ == "__main__":
    {"agent": run_agent, "baseline": run_baseline, "e1": run_e1, "e2": run_e2, "rescore": rescore}[sys.argv[1] if len(sys.argv) > 1 else "agent"]()
