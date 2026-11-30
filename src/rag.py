"""Single-pass RAG: retrieve once, answer once. Used as the baseline against the agent."""
from src.llm import generate
from src.retrieval.search import search

REFUSAL = "The reports I have don't contain this."

ANSWER_PROMPT = """You are a financial analyst answering questions about Indian company annual reports.
Use ONLY the sources below. Cite every fact with its source number, like [1] or [2][3].
If you compute something (growth, difference, ratio), show the numbers you used and the calculation.
If the sources do not contain the answer, reply exactly: "{refusal}"
Do not guess numbers.

Sources:
{context}

Question: {question}
Answer:"""


def format_sources(hits: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] {h['company']} {h['year']}, page {h['page']} ({h['type']}):\n{h['text']}" for i, h in enumerate(hits, 1)
    )


def write_answer(question: str, hits: list[dict]) -> str:
    if not hits:
        return REFUSAL
    return generate(ANSWER_PROMPT.format(refusal=REFUSAL, context=format_sources(hits), question=question))


def answer(question: str, mode: str = "hybrid_rerank", k: int = 5, companies=None, years=None) -> dict:
    hits = search(question, k=k, mode=mode, companies=companies, years=years)
    return {"answer": write_answer(question, hits), "sources": hits, "steps": [f"retrieve ({mode}): {len(hits)} chunks"]}
