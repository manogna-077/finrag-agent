"""Streamlit web UI.

Run from the project folder:
    streamlit run src/ui/app.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from src.ask import MODES, run  # noqa: E402
from src.retrieval.search import known_values  # noqa: E402

st.set_page_config(page_title="FinRAG Agent", page_icon="📊", layout="wide")
st.title("FinRAG Agent")
st.caption("Ask questions about Indian company annual reports. Every answer cites its pages.")

with st.sidebar:
    mode = st.selectbox(
        "Pipeline",
        MODES,
        format_func={
            "agent": "Agent (plan, search, check, retry)",
            "hybrid_rerank": "Hybrid search + reranker",
            "hybrid": "Hybrid search",
            "dense": "Vector search only (baseline)",
        }.get,
    )
    try:
        kv = known_values()
        st.markdown("**Indexed companies**")
        st.write(", ".join(kv["companies"]))
        st.markdown("**Years**")
        st.write(", ".join(kv["years"]))
    except SystemExit as e:
        st.error(str(e))

examples = [
    "What was Infosys's total revenue in FY24?",
    "Compare TCS and Infosys employee attrition in FY24.",
    "What key risks does HDFC Bank highlight?",
]
st.write("Try: " + " · ".join(f"*{e}*" for e in examples))

question = st.chat_input("Ask about revenue, margins, risks, strategy...")
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the reports..."):
            t0 = time.time()
            out = run(question, mode)
            elapsed = time.time() - t0
        st.markdown(out["answer"])
        st.caption(f"{elapsed:.1f}s · {len(out['sources'])} sources · {mode}")
        with st.expander("Sources"):
            for i, h in enumerate(out["sources"], 1):
                st.markdown(f"**[{i}] {h['company']} {h['year']}, page {h['page']}** ({h['type']}) · `{h['source']}`")
                st.text(h["text"][:600] + ("..." if len(h["text"]) > 600 else ""))
        with st.expander("Agent steps"):
            for s in out["steps"]:
                st.write("- " + s)
