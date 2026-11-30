"""Step 3: ask a question, get an answer with page citations.

Usage:
    python -m src.ask "What was Infosys's revenue in FY24?"
    python -m src.ask "What risks does HDFC Bank mention?" --company "HDFC Bank" --year FY24
"""
import argparse

from google import genai
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from sentence_transformers import SentenceTransformer

from src.config import COLLECTION, EMBED_MODEL, GEMINI_API_KEY, GEMINI_MODEL, QDRANT_URL, QUERY_PREFIX

PROMPT = """You are a financial analyst answering questions about Indian company annual reports.
Use ONLY the sources below. Cite every fact with its source number, like [1] or [2][3].
If the sources do not contain the answer, reply exactly: "The reports I have don't contain this."
Do not guess numbers.

Sources:
{context}

Question: {question}
Answer:"""

_model = None


def embedder():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def retrieve(question: str, k: int = 5, company: str | None = None, year: str | None = None):
    must = []
    if company:
        must.append(FieldCondition(key="company", match=MatchValue(value=company)))
    if year:
        must.append(FieldCondition(key="year", match=MatchValue(value=year.upper())))
    vec = embedder().encode(QUERY_PREFIX + question, normalize_embeddings=True).tolist()
    res = QdrantClient(url=QDRANT_URL).query_points(
        COLLECTION, query=vec, limit=k, query_filter=Filter(must=must) if must else None
    )
    return [p.payload | {"score": p.score} for p in res.points]


def answer(question: str, **filters) -> dict:
    hits = retrieve(question, **filters)
    context = "\n\n".join(
        f"[{i}] {h['company']} {h['year']}, page {h['page']}:\n{h['text']}" for i, h in enumerate(hits, 1)
    )
    client = genai.Client(api_key=GEMINI_API_KEY)
    resp = client.models.generate_content(model=GEMINI_MODEL, contents=PROMPT.format(context=context, question=question))
    return {"answer": resp.text, "sources": hits}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--company")
    ap.add_argument("--year")
    args = ap.parse_args()
    if not GEMINI_API_KEY:
        raise SystemExit("Set GEMINI_API_KEY in your .env file first.")

    out = answer(args.question, company=args.company, year=args.year)
    print("\nANSWER\n" + out["answer"].strip())
    print("\nSOURCES")
    for i, h in enumerate(out["sources"], 1):
        print(f"  [{i}] {h['source']}  page {h['page']}  ({h['type']}, score {h['score']:.3f})")


if __name__ == "__main__":
    main()
