"""FinRAG Agent: Streamlit web app.

Run from the project folder:
    streamlit run src/ui/app.py

Tabs
    Ask          chat with the agent; every answer shows its sources and the PDF pages they came from
    Evaluation   accuracy / hit@k / refusal / latency per pipeline, from eval/results/summary.csv
    Documents    indexed reports, upload a new one, rebuild the index
"""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import GEMINI_MODEL, PROCESSED_DIR, RAW_DIR  # noqa: E402
from src.ui import theme  # noqa: E402

EVAL_SUMMARY = ROOT / "eval" / "results" / "summary.csv"
MODE_LABELS = {
    "agent": "Agent (plan, search, check, retry)",
    "hybrid_rerank": "Hybrid search + reranker",
    "hybrid": "Hybrid search",
    "dense": "Vector search only (baseline)",
}
EXAMPLES = [
    "What was Infosys's total revenue in FY24?",
    "Compare employee attrition at TCS and Infosys in FY24.",
    "What key risks does HDFC Bank highlight?",
    "What revenue does Infosys forecast for FY30?",
]

st.set_page_config(page_title="FinRAG Agent", page_icon="◆", layout="wide")
theme.inject()


# ---------- data helpers ----------
def index_stats():
    chunks_file = PROCESSED_DIR / "chunks.jsonl"
    if not chunks_file.exists():
        return None
    companies, years, pages, n = set(), set(), set(), 0
    with chunks_file.open(encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            n += 1
            companies.add(c["company"])
            years.add(c["year"])
            pages.add((c["source"], c["page"]))
    return {"companies": sorted(companies), "years": sorted(years), "pages": len(pages), "chunks": n}


@st.cache_data(show_spinner=False)
def render_page(source: str, page: int, mtime: float):
    """PNG bytes of one PDF page (mtime in the cache key so replaced PDFs re-render)."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(RAW_DIR / source))
    try:
        image = pdf[page - 1].render(scale=1.3).to_pil()
    finally:
        pdf.close()
    from io import BytesIO

    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def run_query(question: str, mode: str) -> dict:
    from src.ask import run

    t0 = time.time()
    out = run(question, mode)
    out["elapsed"] = time.time() - t0
    out["mode"] = mode
    return out


# ---------- rendering helpers ----------
def show_sources(sources: list[dict], key: str):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", expanded=False):
        for i, h in enumerate(sources, 1):
            cols = st.columns([3, 1])
            with cols[0]:
                st.markdown(f"**[{i}] {h['company']} · {h['year']} · page {h['page']}**  \n`{h['source']}` · {h['type']}")
                snippet = h["text"][:500] + ("..." if len(h["text"]) > 500 else "")
                st.caption(snippet)
            with cols[1]:
                pdf_path = RAW_DIR / h["source"]
                if pdf_path.exists() and st.toggle("Show page", key=f"{key}-pg-{i}"):
                    try:
                        st.image(render_page(h["source"], h["page"], pdf_path.stat().st_mtime), width="stretch")
                    except Exception as e:  # rendering is a nice-to-have
                        st.caption(f"Can't render page: {e}")
            st.divider()


def show_steps(steps: list[str]):
    if not steps:
        return
    with st.expander("How the agent got there", expanded=False):
        for s in steps:
            name, _, detail = s.partition(":")
            st.markdown(f"- **{name.strip()}**: {detail.strip()}")


def show_answer(msg: dict, key: str):
    st.markdown(msg["content"])
    st.caption(f"{msg.get('elapsed', 0):.1f}s · {len(msg.get('sources', []))} sources · {MODE_LABELS.get(msg.get('mode'), msg.get('mode'))}")
    show_sources(msg.get("sources", []), key)
    show_steps(msg.get("steps", []))


# ---------- sidebar ----------
stats = index_stats()
with st.sidebar:
    theme.brand("Agentic RAG · annual reports")
    mode = st.radio("Pipeline", list(MODE_LABELS), format_func=MODE_LABELS.get)
    st.divider()
    if stats:
        theme.section_label("Companies")
        st.markdown(", ".join(stats["companies"]))
        theme.section_label("Fiscal years")
        st.markdown(", ".join(stats["years"]))
    else:
        st.warning("No index yet. Add reports in the Documents tab and build the index.")
    st.divider()
    st.caption(f"LLM: {GEMINI_MODEL}")
    if st.button("Clear chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()

# ---------- hero ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
n_reports = len(list(RAW_DIR.glob("*.pdf")))
best_acc = None
if EVAL_SUMMARY.exists():
    try:
        best_acc = float(pd.read_csv(EVAL_SUMMARY)["accuracy_answerable_%"].max())
    except Exception:
        best_acc = None
last_stat = (f"{best_acc:.0f}%", "best eval accuracy") if best_acc is not None and best_acc == best_acc else \
    (str(len(stats["companies"])) if stats else "0", "companies covered")
theme.hero(
    left=[(str(n_reports), "reports indexed"), (f"{stats['pages']:,}" if stats else "0", "pages searchable")],
    right=[(f"{stats['chunks']:,}" if stats else "0", "chunks indexed"), last_stat],
    compact=bool(st.session_state.messages),
)

tab_ask, tab_eval, tab_docs = st.tabs(["Ask", "Evaluation", "Documents"])

# ---------- Ask ----------
with tab_ask:
    if not st.session_state.messages:
        theme.section_label("Try a question")
        with st.container(key="examples"):
            cols = st.columns(len(EXAMPLES))
            for col, ex in zip(cols, EXAMPLES):
                if col.button(ex, width="stretch"):
                    st.session_state.pending = ex
                    st.rerun()

    for i, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                show_answer(msg, key=f"m{i}")

    typed = st.chat_input("Ask about revenue, margins, attrition, risks, strategy...", disabled=stats is None)
    question = typed or st.session_state.pop("pending", None)
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Planning, searching the reports and checking the evidence..."):
                    out = run_query(question, mode)
                msg = {"role": "assistant", "content": out["answer"], "sources": out["sources"],
                       "steps": out["steps"], "elapsed": out["elapsed"], "mode": out["mode"]}
            except SystemExit as e:
                msg = {"role": "assistant", "content": f"⚠️ {e}", "sources": [], "steps": [], "elapsed": 0, "mode": mode}
            except Exception as e:
                msg = {"role": "assistant", "content": f"⚠️ Something went wrong: `{type(e).__name__}: {e}`",
                       "sources": [], "steps": [], "elapsed": 0, "mode": mode}
            show_answer(msg, key=f"m{len(st.session_state.messages)}")
        st.session_state.messages.append(msg)

# ---------- Evaluation ----------
with tab_eval:
    st.markdown("#### How accurate is each pipeline?")
    if not EVAL_SUMMARY.exists():
        st.info(
            "No evaluation runs yet. Write questions in `eval/questions.jsonl`, then run e.g.  \n"
            "`python -m eval.run_eval --mode dense --sleep 4`  \n"
            "`python -m eval.run_eval --mode hybrid_rerank --sleep 4`  \n"
            "`python -m eval.run_eval --mode agent --sleep 4`"
        )
    else:
        df = pd.read_csv(EVAL_SUMMARY)
        latest = df.sort_values("timestamp").groupby("mode", as_index=False).last()
        order = [m for m in ["dense", "hybrid", "hybrid_rerank", "agent"] if m in set(latest["mode"])]
        latest = latest.set_index("mode").loc[order].reset_index()

        best = latest.loc[latest["accuracy_answerable_%"].idxmax()]
        base = latest.iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Best accuracy", f"{best['accuracy_answerable_%']:.0f}%", f"{best['accuracy_answerable_%'] - base['accuracy_answerable_%']:+.0f} pts vs {base['mode']}")
        c2.metric("Hit@k (best)", f"{latest['hit_at_k_%'].max():.0f}%" if latest["hit_at_k_%"].notna().any() else "n/a")
        c3.metric("Correct refusals (best)", f"{latest['correct_refusal_%'].max():.0f}%" if latest["correct_refusal_%"].notna().any() else "n/a")
        c4.metric("Questions", int(latest["n"].max()))

        chart = latest.set_index("mode")[["accuracy_answerable_%", "hit_at_k_%", "correct_refusal_%"]]
        chart.columns = ["Accuracy (answerable)", "Hit@k", "Correct refusals"]
        st.bar_chart(chart, stack=False, y_label="%", height=320, color=theme.LIME_SHADES)

        nice = latest.rename(columns={
            "mode": "Pipeline", "n": "Questions", "accuracy_answerable_%": "Accuracy %", "hit_at_k_%": "Hit@k %",
            "correct_refusal_%": "Refusals %", "overall_%": "Overall %", "latency_mean_s": "Mean s", "latency_p95_s": "p95 s",
        }).drop(columns=["timestamp"])
        st.dataframe(nice, hide_index=True, width="stretch")

        st.markdown("##### Per-question results")
        runs = sorted((ROOT / "eval" / "results").glob("*.jsonl"), reverse=True)
        if runs:
            pick = st.selectbox("Run", runs, format_func=lambda p: p.stem)
            rows = [json.loads(line) for line in pick.open(encoding="utf-8") if line.strip()]
            view = pd.DataFrame(rows)[["id", "type", "question", "correct", "hit", "latency_s", "judge_reason"]]
            only_bad = st.checkbox("Show only wrong answers")
            st.dataframe(view[~view["correct"]] if only_bad else view, hide_index=True, width="stretch")

# ---------- Documents ----------
with tab_docs:
    st.markdown("#### Indexed reports")
    pdfs = sorted(RAW_DIR.glob("*.pdf"))
    if pdfs:
        counts = {}
        if stats:
            with (PROCESSED_DIR / "chunks.jsonl").open(encoding="utf-8") as f:
                for line in f:
                    src = json.loads(line)["source"]
                    counts[src] = counts.get(src, 0) + 1
        st.dataframe(
            pd.DataFrame([{
                "File": p.name,
                "Size (MB)": round(p.stat().st_size / 1e6, 1),
                "Chunks": counts.get(p.name, 0),
                "Status": "indexed" if counts.get(p.name) else "not indexed yet",
            } for p in pdfs]),
            hide_index=True, width="stretch",
        )
    else:
        st.info("No reports yet.")

    st.markdown("#### Add a report")
    up = st.file_uploader("Annual report PDF", type="pdf")
    c1, c2 = st.columns(2)
    company = c1.text_input("Company", placeholder="e.g. Wipro or ICICI Bank")
    year = c2.text_input("Fiscal year", placeholder="e.g. FY24")
    if st.button("Save report", type="primary", disabled=not (up and company and year)):
        safe_company = re.sub(r"[^A-Za-z0-9-]+", "-", company.strip()).strip("-")
        safe_year = re.sub(r"[^A-Za-z0-9]+", "", year.strip().upper())
        target = RAW_DIR / f"{safe_company}_{safe_year}.pdf"
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        target.write_bytes(up.getvalue())
        st.success(f"Saved as {target.name}. Now rebuild the index below.")

    st.markdown("#### Rebuild the index")
    st.caption("Re-reads every PDF in data/raw and rebuilds the search index. Takes a few minutes for large reports.")
    if st.button("Rebuild index", type="primary"):
        from src.ingest import index as indexer
        from src.ingest import parse as parser
        from src.retrieval import search

        with st.status("Rebuilding...", expanded=True) as status:
            st.write("Parsing PDFs...")
            for line in parser.run("auto"):
                st.write("· " + line)
            st.write("Embedding chunks (this is the slow part)...")
            indexer.main()
            for fn in (search._chunks, search._bm25):  # pick up the new chunks without restarting
                fn.cache_clear()
            status.update(label="Index rebuilt", state="complete")
        st.rerun()
