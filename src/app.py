"""Command-line interface. Prints the nodes visited (trace) so you can see the graph working.

    python -m src.app            # interactive chat
    python -m src.app "pregunta" # one question
"""
import sys
import time
import uuid

from src.graph import graph, new_turn


def ask(question: str, thread_id: str, verbose: bool = True) -> dict:
    t0 = time.time()
    state = graph.invoke(new_turn(question), config={"configurable": {"thread_id": thread_id}})
    state["latency_s"] = round(time.time() - t0, 1)
    if verbose:
        print(f"\n  trace: {' -> '.join(state['trace'])}   ({state['latency_s']} s)")
        if state.get("standalone") and state["standalone"] != question:
            print(f"  standalone question: {state['standalone']}")
        print(f"\nUniDesk: {state['answer']}")
        for s in state.get("sources", []):
            print(f"   {s}")
    return state


def main():
    thread_id = str(uuid.uuid4())  # one conversation = one memory thread
    if len(sys.argv) > 1:
        ask(" ".join(sys.argv[1:]), thread_id)
        return
    print("UniDesk – Yachay Tech help desk. Type 'exit' to quit.")
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit", "salir"}:
            break
        if q:
            ask(q, thread_id)


if __name__ == "__main__":
    main()
