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

Evaluated on 30 questions written and checked by hand against the reports (10 lookup, 7 comparison, 6 qualitative,
3 table, 4 unanswerable), each with its source page. An LLM judge compares answers with the verified references.

| Pipeline | Accuracy (answerable) | Hit@k | Correct refusals | Mean latency |
| --- | --- | --- | --- | --- |
| Dense vector search (baseline) | 50.0% | 42.3% | 100% | 1.7 s |
| Hybrid + reranker | 76.9% | 80.8% | 100% | 25.8 s |
| **Agent** | **88.5%** | **84.6%** | **100%** | 66.3 s |

| Question type | Dense | Hybrid + reranker | Agent |
| --- | --- | --- | --- |
| Comparison (n=7) | 14.3% | 28.6% | **85.7%** |
| Lookup (n=10) | 70.0% | 100% | 90.0% |
| Qualitative (n=6) | 83.3% | 100% | 100% |
| Table (n=3) | 0% | 66.7% | 66.7% |
| Unanswerable (n=4) | 100% | 100% | 100% |

Hybrid retrieval and reranking fixed retrieval (the right page is found for 81% of questions, up from 42%).
The agent's per-company planning fixed comparisons (14% → 86%). The cost is latency: the agent makes 3–4 LLM calls
per question and reranks on CPU, on a free API tier with retries. Data: Infosys, TCS (IFRS, USD) and HDFC Bank FY24
annual reports, 1,066 pages.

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
