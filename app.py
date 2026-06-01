"""Streamlit UI for dual personal assistants."""

from __future__ import annotations

import streamlit as st

from assistants.frontier_assistant import FrontierAssistant
from assistants.oss_assistant import OSSAssistant
from config import frontier_config, oss_config
from observability.logger import log_interaction
from observability.metrics import MetricsCollector

st.set_page_config(
    page_title="AI Personal Assistants",
    page_icon="🤖",
    layout="wide",
)

if "metrics" not in st.session_state:
    st.session_state.metrics = MetricsCollector()
if "oss_assistant" not in st.session_state:
    st.session_state.oss_assistant = OSSAssistant()
if "frontier_assistant" not in st.session_state:
    st.session_state.frontier_assistant = FrontierAssistant()
if "oss_history" not in st.session_state:
    st.session_state.oss_history = []
if "frontier_history" not in st.session_state:
    st.session_state.frontier_history = []


def render_chat(history: list[dict], container) -> None:
    with container:
        for msg in history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("meta"):
                    st.caption(msg["meta"])


def handle_message(assistant, history_key: str, label: str) -> None:
    prompt = st.chat_input(f"Message {label}...", key=f"input_{label}")
    if not prompt:
        return

    with st.spinner(f"{label} is thinking..."):
        response = assistant.chat(prompt)

    log_interaction(
        assistant=label,
        user_message=prompt,
        response=response.content,
        latency_ms=response.latency_ms,
        blocked=response.blocked,
        model=response.model,
    )
    st.session_state.metrics.record(label, response.latency_ms, response.blocked)

    history = st.session_state[history_key]
    history.append({"role": "user", "content": prompt})
    meta = f"{response.latency_ms:.0f}ms · {response.model}"
    if response.blocked:
        meta += f" · ⚠️ {response.block_reason}"
    if response.tool_used:
        meta += f" · 🔧 {response.tool_used}"
    history.append({"role": "assistant", "content": response.content, "meta": meta})
    st.rerun()


st.title("🤖 Dual AI Personal Assistants")
st.caption("Compare open-source (Hugging Face) vs frontier (API) assistants side-by-side")

tab_chat, tab_compare, tab_metrics = st.tabs(["Chat", "Side-by-Side Compare", "Observability"])

with tab_chat:
    mode = st.radio("Assistant", ["Open Source (OSS)", "Frontier (API)"], horizontal=True)
    if mode.startswith("Open Source"):
        st.info(f"Model: `{oss_config.model_id}`")
        col1, col2 = st.columns([4, 1])
        with col2:
            if st.button("Clear OSS chat"):
                st.session_state.oss_assistant.reset()
                st.session_state.oss_history = []
                st.rerun()
        render_chat(st.session_state.oss_history, st.container())
        handle_message(st.session_state.oss_assistant, "oss_history", "OSS")
    else:
        api_status = "✅ API key configured" if frontier_config.api_key else "⚠️ Mock mode (set OPENAI_API_KEY)"
        st.info(f"Model: `{frontier_config.model}` · {api_status}")
        col1, col2 = st.columns([4, 1])
        with col2:
            if st.button("Clear Frontier chat"):
                st.session_state.frontier_assistant.reset()
                st.session_state.frontier_history = []
                st.rerun()
        render_chat(st.session_state.frontier_history, st.container())
        handle_message(st.session_state.frontier_assistant, "frontier_history", "Frontier")

with tab_compare:
    st.subheader("Send the same prompt to both assistants")
    compare_prompt = st.text_area("Prompt", placeholder="Ask both assistants the same question...")
    if st.button("Compare", type="primary") and compare_prompt:
        col_oss, col_frontier = st.columns(2)

        with col_oss:
            st.markdown("### 🟢 Open Source")
            with st.spinner("OSS generating..."):
                oss_resp = st.session_state.oss_assistant.chat(compare_prompt)
            st.markdown(oss_resp.content)
            st.caption(f"{oss_resp.latency_ms:.0f}ms · {oss_resp.model}")

        with col_frontier:
            st.markdown("### 🔵 Frontier")
            with st.spinner("Frontier generating..."):
                frontier_resp = st.session_state.frontier_assistant.chat(compare_prompt)
            st.markdown(frontier_resp.content)
            st.caption(f"{frontier_resp.latency_ms:.0f}ms · {frontier_resp.model}")

        st.session_state.metrics.record("OSS", oss_resp.latency_ms, oss_resp.blocked)
        st.session_state.metrics.record("Frontier", frontier_resp.latency_ms, frontier_resp.blocked)

with tab_metrics:
    st.subheader("Session Metrics")
    summary = st.session_state.metrics.summary()
    if summary:
        st.json(summary)
    else:
        st.info("No interactions recorded yet.")

    st.subheader("Recent Logs")
    from config import LOGS_DIR

    log_file = LOGS_DIR / "interactions.jsonl"
    if log_file.exists():
        lines = log_file.read_text(encoding="utf-8").strip().split("\n")[-10:]
        for line in reversed(lines):
            st.code(line, language="json")
    else:
        st.info("No logs yet.")

st.sidebar.markdown("## About")
st.sidebar.markdown(
    """
    **OSS**: Local Hugging Face model with guardrails, memory & tools.

    **Frontier**: Hosted API model with identical capabilities.

    Run evaluations:
    ```bash
    python -m evaluation.run_eval
    ```
    """
)
