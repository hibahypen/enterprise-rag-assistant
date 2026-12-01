"""Chat interface for the RAG API. Start the API first, then: streamlit run ui/app.py

The page only talks to the API over HTTP (POST /ask, GET /health). Model output is shown
with st.text, which does not parse Markdown or HTML.
"""

from __future__ import annotations

import os
import sys
from dataclasses import asdict
from pathlib import Path

# `streamlit run ui/app.py` puts ui/ on sys.path, not the repository root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src.api.schemas import MAX_K, MAX_QUESTION_CHARS  # noqa: E402
from ui import client  # noqa: E402

st.set_page_config(page_title="Enterprise RAG Assistant")
st.title("Enterprise RAG Assistant")

base_url = client.api_base_url(os.environ)
health = client.check_health(base_url)
if health.ok:
    st.success(f"{health.message} ({base_url})")
else:
    st.error(health.message)

if "history" not in st.session_state:
    st.session_state.history = []
history: list[dict] = st.session_state.history

with st.sidebar:
    mode = st.selectbox(
        "Retrieval mode", client.MODES, index=client.MODES.index(client.DEFAULT_MODE)
    )
    k = st.slider("Chunks to retrieve (k)", 1, MAX_K, client.DEFAULT_K)
    if st.button("Clear chat"):
        history.clear()
    last_question = next((m["text"] for m in reversed(history) if m["role"] == "user"), None)
    st.divider()
    st.caption(
        "Compare runs the last question with dense, BM25 and hybrid retrieval, one after "
        "another. It takes about 3 times longer than one answer."
    )
    compare = st.button("Compare the three modes", disabled=last_question is None)


def show(entry: dict) -> None:
    """Render one history entry as plain text."""
    with st.chat_message(entry["role"]):
        if entry["role"] == "user":
            st.text(entry["text"])
        elif "error" in entry:
            st.error(entry["error"])
        else:
            ans = entry["answer"]
            if entry.get("compare"):
                st.caption(f"Comparison: {ans['mode']}")
            st.text(ans["text"])
            if not ans["grounded"]:
                st.warning(client.NOT_VERIFIED)
            sources = client.format_sources(ans["sources"])
            st.text("Sources: " + ("; ".join(sources) if sources else "none"))
            st.caption(f"Mode: {ans['mode']} | Latency: {client.format_latency(ans['latency_ms'])}")


def run_question(question: str, mode: str, compare: bool = False) -> dict:
    with st.spinner(f"Waiting for the answer ({mode})..."):
        try:
            payload = client.build_ask_payload(question, mode, k)
            answer = client.ask(base_url, payload)
        except client.ApiError as exc:
            return {"role": "assistant", "error": str(exc)}
    return {"role": "assistant", "answer": asdict(answer), "compare": compare}


for entry in history:
    show(entry)

question = st.chat_input("Ask a question about the documents", max_chars=MAX_QUESTION_CHARS)
if question:
    history.append({"role": "user", "text": question})
    show(history[-1])
    history.append(run_question(question, mode))
    # The sidebar was drawn before this question existed; redraw so Compare is enabled.
    st.rerun()
elif compare and last_question:
    st.warning("Comparing the three modes: this takes about 3 times longer.")
    for m in client.MODES:  # one at a time: both models share 8 GB of RAM
        history.append(run_question(last_question, m, compare=True))
        show(history[-1])
