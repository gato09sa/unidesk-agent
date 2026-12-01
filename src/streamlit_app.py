"""Streamlit chat UI (R13, optional bonus).   streamlit run src/streamlit_app.py"""
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so `src.` imports work under streamlit

import streamlit as st  # noqa: E402

from src.app import ask  # noqa: E402

st.set_page_config(page_title="UniDesk – Yachay Tech", page_icon="🎓")
st.title("🎓 UniDesk")
st.caption("Student help desk for Yachay Tech regulations and the 2026 academic calendar · runs locally on Ollama")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.chat = []

with st.sidebar:
    st.markdown("**Try:**\n- ¿Cuándo son los exámenes finales?\n- What happens if I fail a course twice?\n"
                "- ¿Qué requisitos tiene la beca y hasta cuándo son las matrículas?")
    if st.button("New conversation"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.chat = []

for role, text, meta in st.session_state.chat:
    with st.chat_message(role):
        st.markdown(text)
        if meta:
            with st.expander("Route, sources and trace"):
                st.markdown(meta)

if question := st.chat_input("Ask about rules, fees, scholarships or dates..."):
    st.session_state.chat.append(("user", question, None))
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            state = ask(question, st.session_state.thread_id, verbose=False)
        st.markdown(state["answer"])
        meta = (f"**Route:** `{state.get('route')}` — {state.get('route_reason', '')}  \n"
                f"**Trace:** {' → '.join(state['trace'])}  \n**Latency:** {state['latency_s']} s  \n"
                + "".join(f"- {s}\n" for s in state.get("sources", [])))
        with st.expander("Route, sources and trace"):
            st.markdown(meta)
    st.session_state.chat.append(("assistant", state["answer"], meta))
