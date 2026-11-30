"""Step 2: chunk the parsed pages, embed them and load them into Qdrant.

Usage:
    python -m src.ingest.index
"""
import json
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from src.config import COLLECTION, EMBED_MODEL, PROCESSED_DIR, QDRANT_URL

CHUNK_WORDS = 350   # ~450-500 tokens
OVERLAP_WORDS = 60
BATCH = 64


def chunk_record(rec: dict):
    """Split one page into overlapping word windows. Chunks never cross pages,
    so every chunk keeps an exact page number for citations."""
    if rec["type"] == "table":  # keep tables whole
        yield rec["text"]
        return
    words = rec["text"].split()
    step = CHUNK_WORDS - OVERLAP_WORDS
    for start in range(0, max(len(words), 1), step):
        piece = words[start : start + CHUNK_WORDS]
        if len(piece) >= 20:  # skip tiny fragments (headers, page numbers)
            yield " ".join(piece)
        if start + CHUNK_WORDS >= len(words):
            break


def load_chunks():
    for path in sorted(PROCESSED_DIR.glob("*.jsonl")):
        if path.name == "chunks.jsonl":
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                for i, text in enumerate(chunk_record(rec)):
                    yield {
                        "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{rec['source']}|{rec['page']}|{rec['type']}|{i}")),
                        "text": text,
                        "company": rec["company"],
                        "year": rec["year"],
                        "page": rec["page"],
                        "type": rec["type"],
                        "source": rec["source"],
                    }


def main():
    chunks = list(load_chunks())
    if not chunks:
        print("No parsed data found. Run `python -m src.ingest.parse` first.")
        return
    print(f"{len(chunks)} chunks to embed with {EMBED_MODEL}")
    # Save all chunks too: BM25 keyword search reads them from this file.
    with (PROCESSED_DIR / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    model = SentenceTransformer(EMBED_MODEL)
    client = QdrantClient(url=QDRANT_URL)
    dim = model.get_sentence_embedding_dimension()
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(COLLECTION, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))

    for i in tqdm(range(0, len(chunks), BATCH), desc="Embedding"):
        batch = chunks[i : i + BATCH]
        vecs = model.encode([c["text"] for c in batch], normalize_embeddings=True)
        client.upsert(
            COLLECTION,
            points=[
                PointStruct(id=c["id"], vector=v.tolist(), payload={k: c[k] for k in c if k != "id"})
                for c, v in zip(batch, vecs)
            ],
        )
    print(f"Done. Collection '{COLLECTION}' has {client.count(COLLECTION).count} chunks.")


if __name__ == "__main__":
    main()
