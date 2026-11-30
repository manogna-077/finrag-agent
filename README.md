# FinRAG Agent

An AI analyst that answers questions about Indian listed companies from their annual reports, with page-level citations.

> Status: Week 1 — basic RAG pipeline (parse → chunk → embed → retrieve → answer with citations).

## Day 1 setup

```bash
# 1. Python environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. API key
cp .env.example .env               # Windows: copy .env.example .env
# then open .env and paste your Gemini key (https://aistudio.google.com/apikey)

# 3. Vector database
docker compose up -d               # Qdrant dashboard: http://localhost:6333/dashboard
```

## Add data

Download 3 annual reports (company Investor Relations page, or NSE/BSE) into `data/raw/`, named `COMPANY_FY.pdf`:

```
data/raw/Infosys_FY24.pdf
data/raw/TCS_FY24.pdf
data/raw/HDFC-Bank_FY24.pdf     # use - for spaces
```

## Run the pipeline

```bash
python -m src.ingest.parse          # PDFs -> page records (data/processed/*.jsonl)
python -m src.ingest.index          # chunk + embed + load into Qdrant
python -m src.ask "What was Infosys's total revenue in FY24?"
python -m src.ask "What are the key risks?" --company "HDFC Bank" --year FY24
```

## Project layout

```
src/config.py          settings from .env
src/ingest/parse.py    PDF -> page-level JSONL (PyMuPDF now, Docling later)
src/ingest/index.py    chunking, embeddings, Qdrant upload
src/ask.py             retrieval + Gemini answer with citations
eval/                  evaluation set (Week 2)
```
