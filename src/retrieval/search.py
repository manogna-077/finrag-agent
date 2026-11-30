"""Retrieval: dense (vectors), BM25 (keywords), hybrid (both, fused) and a reranker.

Modes, from simplest to strongest:
    dense          vector search only (the Week 1 baseline)
    hybrid         vector + BM25, merged with Reciprocal Rank Fusion
    hybrid_rerank  hybrid, then a cross-encoder re-scores the top candidates
"""
import json
import re
from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny
from rank_bm25 import BM25Okapi

from src.config import COLLECTION, EMBED_MODEL, PROCESSED_DIR, QDRANT_URL, QUERY_PREFIX, RERANK_MODEL

CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"
RRF_K = 60
CANDIDATES = 30


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9.%-]*", text.lower())


@lru_cache(maxsize=1)
def _chunks():
    if not CHUNKS_FILE.exists():
        raise SystemExit("No chunks found. Run `python -m src.ingest.index` first.")
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@lru_cache(maxsize=1)
def _bm25():
    return BM25Okapi([tokenize(c["text"]) for c in _chunks()])


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL)


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANK_MODEL)


@lru_cache(maxsize=1)
def _qdrant():
    return QdrantClient(url=QDRANT_URL)


def known_values() -> dict:
    """Companies and years present in the index (the agent uses these for filters)."""
    chunks = _chunks()
    return {
        "companies": sorted({c["company"] for c in chunks}),
        "years": sorted({c["year"] for c in chunks}),
    }


def _matches(c: dict, companies, years) -> bool:
    return (not companies or c["company"] in companies) and (not years or c["year"] in years)


def dense_search(query: str, k: int, companies=None, years=None) -> list[dict]:
    must = []
    if companies:
        must.append(FieldCondition(key="company", match=MatchAny(any=list(companies))))
    if years:
        must.append(FieldCondition(key="year", match=MatchAny(any=list(years))))
    vec = _embedder().encode(QUERY_PREFIX + query, normalize_embeddings=True).tolist()
    res = _qdrant().query_points(COLLECTION, query=vec, limit=k, query_filter=Filter(must=must) if must else None)
    return [{"id": str(p.id), **p.payload, "score": float(p.score)} for p in res.points]


def bm25_search(query: str, k: int, companies=None, years=None) -> list[dict]:
    scores = _bm25().get_scores(tokenize(query))
    chunks = _chunks()
    order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    out = []
    for i in order:
        if scores[i] <= 0:
            break
        if _matches(chunks[i], companies, years):
            out.append({**chunks[i], "score": float(scores[i])})
            if len(out) == k:
                break
    return out


def rrf_merge(*result_lists: list[dict]) -> list[dict]:
    """Reciprocal Rank Fusion: reward chunks that rank high in any list."""
    fused, by_id = {}, {}
    for results in result_lists:
        for rank, r in enumerate(results):
            fused[r["id"]] = fused.get(r["id"], 0.0) + 1.0 / (RRF_K + rank + 1)
            by_id.setdefault(r["id"], r)
    ranked = sorted(fused, key=fused.get, reverse=True)
    return [{**by_id[i], "score": fused[i]} for i in ranked]


def rerank(query: str, hits: list[dict], k: int) -> list[dict]:
    if not hits:
        return []
    scores = _reranker().predict([(query, h["text"]) for h in hits])
    ranked = sorted(zip(hits, scores), key=lambda x: x[1], reverse=True)[:k]
    return [{**h, "score": float(s)} for h, s in ranked]


def search(query: str, k: int = 5, mode: str = "hybrid_rerank", companies=None, years=None) -> list[dict]:
    if mode == "dense":
        return dense_search(query, k, companies, years)
    fused = rrf_merge(
        dense_search(query, CANDIDATES, companies, years),
        bm25_search(query, CANDIDATES, companies, years),
    )
    if mode == "hybrid":
        return fused[:k]
    if mode == "hybrid_rerank":
        return rerank(query, fused[:CANDIDATES], k)
    raise ValueError(f"Unknown mode: {mode}")
