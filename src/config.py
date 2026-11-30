"""Shared settings, read from the .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
# Leave QDRANT_URL empty to use Qdrant's local mode (a folder on disk, no Docker needed).
# Set it to http://localhost:6333 to use a Qdrant server started with `docker compose up -d`.
QDRANT_URL = os.getenv("QDRANT_URL", "").strip()
QDRANT_PATH = ROOT / "data" / "qdrant_local"
COLLECTION = os.getenv("COLLECTION", "annual_reports")

# BGE models work best when queries carry this instruction (documents don't need it).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


from functools import lru_cache


@lru_cache(maxsize=1)
def qdrant_client():
    """One shared Qdrant connection: a server if QDRANT_URL is set, otherwise local on-disk mode
    (local mode allows only one connection per folder, so it is opened once and reused)."""
    from qdrant_client import QdrantClient

    if QDRANT_URL:
        return QdrantClient(url=QDRANT_URL)
    import atexit

    QDRANT_PATH.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(QDRANT_PATH))
    atexit.register(client.close)  # close cleanly so exit doesn't print an error
    return client
