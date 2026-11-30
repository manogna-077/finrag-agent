"""The self-correcting agent, built with LangGraph.

    plan -> retrieve -> grade --(enough evidence)--> answer
                ^          |
                +-rewrite--+  (weak evidence, up to MAX_ATTEMPTS)

plan:     splits the question into sub-queries (one per company/year for comparisons)
          and picks company/year filters from what is actually in the index.
retrieve: hybrid search + rerank for every sub-query, merged and de-duplicated.
grade:    the LLM checks whether the evidence answers the question; if not,
          it proposes better search queries.
answer:   writes a cited answer, or declines if evidence is still missing.
"""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from src.llm import generate
from src.rag import format_sources, write_answer
from src.retrieval.search import known_values, search

MAX_ATTEMPTS = 2       # retrieval rounds after the first
PER_QUERY_K = 4
MAX_SOURCES = 12


class State(TypedDict, total=False):
    question: str
    sub_queries: list[str]
    companies: list[str]
    years: list[str]
    hits: list[dict]
    attempts: int
    sufficient: bool
    answer: str
    steps: list[str]


PLAN_PROMPT = """You plan searches over Indian company annual reports.
Companies in the index: {companies}
Fiscal years in the index: {years}

Question: {question}

Return JSON with:
- "sub_queries": 1-4 short search queries. For comparisons, write one query per company and/or year.
- "companies": companies from the list above that the question is about ([] if none or all).
- "years": fiscal years from the list above that the question is about ([] if not specified).
Use the exact spellings from the lists."""

GRADE_PROMPT = """Do these sources contain enough information to fully answer the question?

Question: {question}

Sources:
{context}

Return JSON with:
- "sufficient": true or false
- "missing": what information is missing (empty if sufficient)
- "better_queries": 1-3 new search queries to find the missing information (empty if sufficient)"""


def plan(state: State) -> State:
    kv = known_values()
    out = generate(
        PLAN_PROMPT.format(companies=kv["companies"], years=kv["years"], question=state["question"]), as_json=True
    ) or {}
    companies = [c for c in out.get("companies", []) if c in kv["companies"]]
    years = [y for y in out.get("years", []) if y in kv["years"]]
    queries = [q for q in out.get("sub_queries", []) if isinstance(q, str) and q.strip()] or [state["question"]]
    return {
        "sub_queries": queries[:4],
        "companies": companies,
        "years": years,
        "attempts": 0,
        "hits": [],
        "steps": [f"plan: {len(queries[:4])} queries {queries[:4]}; filters companies={companies} years={years}"],
    }


def retrieve(state: State) -> State:
    seen = {h["id"] for h in state.get("hits", [])}
    hits = list(state.get("hits", []))
    for q in state["sub_queries"]:
        for h in search(q, k=PER_QUERY_K, companies=state.get("companies"), years=state.get("years")):
            if h["id"] not in seen:
                seen.add(h["id"])
                hits.append(h)
    hits = hits[:MAX_SOURCES]
    return {"hits": hits, "steps": state["steps"] + [f"retrieve: {len(hits)} chunks total"]}


def grade(state: State) -> State:
    out = generate(
        GRADE_PROMPT.format(question=state["question"], context=format_sources(state["hits"])), as_json=True
    ) or {}
    sufficient = bool(out.get("sufficient", False))
    step = "grade: evidence sufficient" if sufficient else f"grade: missing -> {out.get('missing', '?')}"
    new_queries = [q for q in out.get("better_queries", []) if isinstance(q, str) and q.strip()][:3]
    return {
        "sufficient": sufficient,
        "sub_queries": new_queries or state["sub_queries"],
        "steps": state["steps"] + [step],
    }


def rewrite(state: State) -> State:
    return {
        "attempts": state["attempts"] + 1,
        "steps": state["steps"] + [f"rewrite: searching again with {state['sub_queries']}"],
    }


def route_after_grade(state: State) -> str:
    if state["sufficient"] or state["attempts"] >= MAX_ATTEMPTS:
        return "answer"
    return "rewrite"


def answer(state: State) -> State:
    text = write_answer(state["question"], state["hits"])
    return {"answer": text, "steps": state["steps"] + ["answer: written"]}


def build_graph():
    g = StateGraph(State)
    for name, fn in [("plan", plan), ("retrieve", retrieve), ("grade", grade), ("rewrite", rewrite), ("answer", answer)]:
        g.add_node(name, fn)
    g.add_edge(START, "plan")
    g.add_edge("plan", "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", route_after_grade, {"answer": "answer", "rewrite": "rewrite"})
    g.add_edge("rewrite", "retrieve")
    g.add_edge("answer", END)
    return g.compile()


_graph = None


def run_agent(question: str) -> dict:
    global _graph
    if _graph is None:
        _graph = build_graph()
    final = _graph.invoke({"question": question})
    return {"answer": final["answer"], "sources": final["hits"], "steps": final["steps"]}
