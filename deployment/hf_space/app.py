"""Hugging Face Spaces deployment — OSS assistant only."""

import streamlit as st

from assistants.oss_assistant import OSSAssistant
from config import oss_config
from observability.logger import log_interaction

st.set_page_config(page_title="OSS Personal Assistant", page_icon="🤖")

if "assistant" not in st.session_state:
    st.session_state.assistant = OSSAssistant()
if "history" not in st.session_state:
    st.session_state.history = []

st.title("🤖 Open Source Personal Assistant")
st.caption(f"Powered by `{oss_config.model_id}` on Hugging Face Spaces")

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            st.caption(msg["meta"])

if prompt := st.chat_input("How can I help?"):
    with st.spinner("Thinking..."):
        resp = st.session_state.assistant.chat(prompt)

    log_interaction("OSS-Space", prompt, resp.content, resp.latency_ms, resp.blocked)

    st.session_state.history.append({"role": "user", "content": prompt})
    meta = f"{resp.latency_ms:.0f}ms"
    if resp.blocked:
        meta += f" · ⚠️ {resp.block_reason}"
    st.session_state.history.append({"role": "assistant", "content": resp.content, "meta": meta})
    st.rerun()

if st.sidebar.button("Clear chat"):
    st.session_state.assistant.reset()
    st.session_state.history = []
    st.rerun()

st.sidebar.markdown("### Features")
st.sidebar.markdown("- Multi-turn memory\n- Safety guardrails\n- Tool use (time, calculator)")
