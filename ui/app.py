"""Chat interface for the RAG API. Start the API first, then: streamlit run ui/app.py

The page only talks to the API over HTTP (POST /ask/stream, GET /health). Model output
and retrieved passages are shown with st.text, which does not parse Markdown or HTML.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# `streamlit run ui/app.py` puts ui/ on sys.path, not the repository root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src.api.schemas import MAX_K, MAX_QUESTION_CHARS  # noqa: E402
from ui import client  # noqa: E402

st.set_page_config(page_title="Enterprise RAG Assistant", layout="wide")

base_url = client.api_base_url(os.environ)
health = client.check_health(base_url)

st.title("Enterprise RAG Assistant")
st.caption("Answers grounded in three NIST documents, with page citations.")
st.caption("The documents are in English; questions work best in English.")
if health.ok:
    st.badge(health.message, color="blue" if health.warming_up else "green")
else:
    st.badge(health.message, color="red")

state = st.session_state
if "history" not in state:
    state.history = []
history: list[dict] = state.history

with st.sidebar:
    st.header("Settings")
    mode = st.segmented_control(
        "Retrieval mode", client.MODES, default=client.DEFAULT_MODE, required=True
    )
    k = st.slider("Chunks to retrieve (k)", 1, MAX_K, client.DEFAULT_K)
    if st.button("Clear chat"):
        history.clear()
    last_question = next((m["text"] for m in reversed(history) if m["role"] == "user"), None)
    st.divider()
    st.subheader("Compare modes")
    st.caption(
        "Runs the last question with dense, BM25 and hybrid retrieval, one after another. "
        "It takes about 3 times longer than one answer."
    )
    compare = st.button("Compare the three modes", disabled=last_question is None)


def show_final(final: client.Final, elapsed: float | None, compact: bool = False) -> None:
    """Badge, answer text, source cards (or a short list when compact), mode and latency."""
    label, color = client.answer_status(final)
    st.badge(label, color=color)
    st.text(final.answer)
    if compact:
        sources = client.format_sources(final.sources)
        st.text("Sources: " + ("; ".join(sources) if sources else "none"))
    else:
        for title, passage in client.source_cards(final.sources):
            with st.expander(title):
                st.text(passage)
    timing = f"answered in {elapsed:.1f} s, " if elapsed is not None else ""
    st.caption(f"Mode: {final.mode} | {timing}latency {client.format_latency(final.latency_ms)}")


def ask_live(question: str, mode: str) -> dict:
    """Stream one answer into the current container; return the history entry."""
    status = st.status("Searching documents", expanded=False)
    placeholder = st.empty()
    t0 = time.perf_counter()
    parts: list[str] = []
    final = None
    last_update = 0.0
    try:
        payload = client.build_ask_payload(question, mode, k)
        for kind, value in client.stream_ask(base_url, payload):
            now = time.perf_counter() - t0
            if kind == "retrieved":
                status.update(label=f"Writing answer ({now:.1f} s)")
            elif kind == "token":
                parts.append(value)
                placeholder.text("".join(parts))
                if now - last_update > 0.25:  # do not redraw the label on every token
                    status.update(label=f"Writing answer ({now:.1f} s)")
                    last_update = now
            elif kind == "final":
                final = value
    except client.ApiError as exc:
        status.update(label="Failed", state="error")
        placeholder.empty()
        return {"role": "assistant", "mode": mode, "error": str(exc)}
    elapsed = time.perf_counter() - t0
    status.update(label=f"Answered in {elapsed:.1f} s", state="complete")
    placeholder.empty()  # the validated final answer is drawn from history
    return {"role": "assistant", "mode": mode, "final": final, "elapsed": elapsed}


def show_entry(entry: dict) -> None:
    if entry["role"] == "user":
        with st.chat_message("user"):
            st.text(entry["text"])
    elif entry["role"] == "assistant":
        with st.chat_message("assistant"):
            if "error" in entry:
                st.error(entry["error"])
            else:
                show_final(entry["final"], entry["elapsed"])
    else:  # comparison of the three modes
        with st.chat_message("assistant"):
            st.caption(f"Comparison of the three modes for: {entry['question']}")
            for col, result in zip(
                st.columns(len(entry["results"])), entry["results"], strict=True
            ):
                with col:
                    st.subheader(result["mode"])
                    if "error" in result:
                        st.error(result["error"])
                    else:
                        show_final(result["final"], result["elapsed"], compact=True)


if not history:
    st.subheader("Example questions")
    cols = st.columns(2)
    for i, example in enumerate(client.EXAMPLE_QUESTIONS):
        if cols[i % 2].button(example, key=f"example-{i}", width="stretch"):
            state.pending = example

for entry in history:
    show_entry(entry)

question = st.chat_input("Ask a question about the documents", max_chars=MAX_QUESTION_CHARS)
question = question or state.pop("pending", None)
if question:
    history.append({"role": "user", "text": question})
    show_entry(history[-1])
    with st.chat_message("assistant"):
        result = ask_live(question, mode)
    history.append(result)
    st.rerun()  # redraw with the validated answer and an enabled Compare button
elif compare and last_question:
    with st.chat_message("assistant"):
        st.warning("Comparing the three modes: this takes about 3 times longer.")
        st.caption(f"Comparison of the three modes for: {last_question}")
        results = []
        for col, m in zip(st.columns(len(client.MODES)), client.MODES, strict=True):
            with col:  # one mode at a time: both models share 8 GB of RAM
                st.subheader(m)
                results.append(ask_live(last_question, m))
    history.append({"role": "compare", "question": last_question, "results": results})
    st.rerun()
