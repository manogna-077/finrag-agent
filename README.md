# FinRAG Agent

An agentic RAG system that answers questions about Indian listed companies from their annual reports, with page-level citations — and declines when the reports don't contain the answer.

**Stack:** Python · LangGraph · Qdrant · BM25 + dense hybrid search · cross-encoder reranker · Gemini · Streamlit

## How it works

```
Ingestion (once)
  PDFs -> parse (PyMuPDF / Docling) -> page-aware chunks + metadata -> embeddings -> Qdrant  (+ BM25 index)

Answering (every question) — LangGraph agent
  plan (split into sub-queries, pick company/year filters)
    -> retrieve (hybrid search + RRF fusion + cross-encoder rerank)
    -> grade (is the evidence enough?)
         weak   -> rewrite queries -> retrieve again (max 2 retries)
         strong -> answer with [n] citations, or decline
```

## Results

Evaluated on N questions written from the reports (lookup, comparison, qualitative, table, unanswerable).

| Pipeline | Accuracy (answerable) | Hit@k | Correct refusals | p95 latency |
| --- | --- | --- | --- | --- |
| Dense only (baseline) | _fill in_ | | | |
| Hybrid + rerank | | | | |
| Agent | | | | |

_Fill this table from `eval/results/summary.csv`._

## Setup (Windows, PowerShell)

```powershell
uv venv --python 3.12
uv pip install -r requirements.txt
.venv\Scripts\activate
copy .env.example .env        # then paste your Gemini key into .env
```

Qdrant runs in local mode by default (stored in `data/qdrant_local/`, no Docker). To use a Qdrant server instead, run `docker compose up -d` and set `QDRANT_URL=http://localhost:6333` in `.env`.

## Run

1. Put annual reports in `data/raw/`, named `COMPANY_FY.pdf` (use `-` for spaces): `Infosys_FY24.pdf`, `HDFC-Bank_FY24.pdf`.
2. Build the index:
   ```
   python -m src.ingest.parse
   python -m src.ingest.index
   ```
3. Ask from the command line:
   ```
   python -m src.ask "Compare TCS and Infosys attrition in FY24"
   python -m src.ask "What was Infosys's revenue in FY24?" --mode dense
   ```
4. Or open the web app:
   ```
   streamlit run src/ui/app.py
   ```

## Evaluate

1. Copy `eval/questions.example.jsonl` to `eval/questions.jsonl` and write 30+ questions with answers and page numbers taken from the reports. Include a few unanswerable ones.
2. Run each pipeline (use `--sleep 4` on a free API tier):
   ```
   python -m eval.run_eval --mode dense --sleep 4
   python -m eval.run_eval --mode hybrid_rerank --sleep 4
   python -m eval.run_eval --mode agent --sleep 4
   ```
3. Compare runs in `eval/results/summary.csv`; per-question details are in `eval/results/*.jsonl`.

## Project layout

```
src/ingest/parse.py       PDF -> page records (PyMuPDF, or --engine docling for tables)
src/ingest/index.py       chunking, embeddings, Qdrant + chunk store for BM25
src/retrieval/search.py   dense, BM25, RRF fusion, cross-encoder rerank
src/agent/graph.py        LangGraph agent: plan -> retrieve -> grade -> rewrite/answer
src/rag.py                single-pass RAG baseline + answer prompt
src/llm.py                Gemini calls with retries and JSON mode
src/ui/app.py             Streamlit app with sources and agent steps
eval/run_eval.py          accuracy, hit@k, refusal rate, latency
```
