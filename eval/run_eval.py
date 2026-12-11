"""Evaluate a pipeline on eval/questions.jsonl and record the scores.

Usage:
    python -m eval.run_eval --mode dense            # baseline
    python -m eval.run_eval --mode hybrid_rerank
    python -m eval.run_eval --mode agent
    python -m eval.run_eval --mode agent --limit 5 --sleep 4   # quick test, gentle on rate limits

Each run writes per-question results to eval/results/ and appends one row to
eval/results/summary.csv, so you can compare pipelines side by side.

Metrics
    hit@k            the correct page is among the retrieved sources (answerable questions)
    correct          an LLM judge says the answer matches the reference answer
    refusal_ok       on unanswerable questions, the system declined instead of guessing
    latency          seconds per question (mean and p95)
"""
import argparse
import csv
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

from src.ask import MODES, run
from src.llm import generate
from src.rag import REFUSAL

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"

JUDGE_PROMPT = """You are grading a financial question-answering system.

Question: {question}
Reference answer: {reference}
System answer: {answer}

Is the system answer correct? It is correct if it states the same key facts and numbers as the
reference (small rounding or unit differences such as crore vs. Rs cr are fine). Extra correct
detail is fine. A missing or wrong key number is incorrect.

Return JSON: {{"correct": true or false, "reason": "<one short sentence>"}}"""


def is_refusal(text: str) -> bool:
    t = text.lower()
    return REFUSAL.lower()[:30] in t or "don't contain" in t or "do not contain" in t or "not in the reports" in t


def page_hit(q: dict, sources: list[dict]) -> bool:
    pages = set(q.get("pages") or [])
    company = q.get("company")
    return any(
        s["page"] in pages and (not company or s["company"].lower() == company.lower()) for s in sources
    )


def load_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip() and not line.startswith("//")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES, default="agent")
    ap.add_argument("--file", default=str(EVAL_DIR / "questions.jsonl"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sleep", type=float, default=0, help="seconds to wait between questions (rate limits)")
    ap.add_argument("--resume", action="store_true",
                    help="continue the newest unfinished run for this mode instead of starting over")
    args = ap.parse_args()

    path = Path(args.file)
    if not path.exists():
        raise SystemExit(f"{path} not found. Copy eval/questions.example.jsonl to eval/questions.jsonl and fill it in.")
    questions = load_questions(path)[: args.limit or None]
    RESULTS_DIR.mkdir(exist_ok=True)

    # Each finished question is saved straight away, so an interrupted run loses nothing.
    rows, out_path = [], None
    if args.resume:
        partial = sorted(RESULTS_DIR.glob(f"{args.mode}_*.partial.jsonl"))
        if partial:
            out_path = partial[-1]
            with out_path.open(encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
            print(f"Resuming {out_path.name}: {len(rows)} of {len(questions)} questions already done")
        else:
            print("No unfinished run to resume; starting a new one.")
    if out_path is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_path = RESULTS_DIR / f"{args.mode}_{stamp}.partial.jsonl"
    stamp = out_path.name[len(args.mode) + 1:].split(".")[0]
    done_ids = {r["id"] for r in rows}

    for i, q in enumerate(questions, 1):
        if q.get("id", i) in done_ids:
            continue
        t0 = time.time()
        try:
            out = run(q["question"], args.mode)
        except Exception as e:  # keep going; record the failure
            out = {"answer": f"ERROR: {e}", "sources": [], "steps": []}
        latency = time.time() - t0
        unanswerable = q.get("type") == "unanswerable"

        if unanswerable:
            correct = is_refusal(out["answer"])
            reason = "declined" if correct else "answered an unanswerable question"
            hit = None
        else:
            verdict = generate(
                JUDGE_PROMPT.format(question=q["question"], reference=q["answer"], answer=out["answer"]), as_json=True
            ) or {}
            correct = bool(verdict.get("correct", False))
            reason = verdict.get("reason", "")
            hit = page_hit(q, out["sources"]) if q.get("pages") else None

        row = {
            "id": q.get("id", i),
            "type": q.get("type", ""),
            "question": q["question"],
            "reference": q.get("answer", ""),
            "answer": out["answer"],
            "correct": correct,
            "hit": hit,
            "latency_s": round(latency, 2),
            "judge_reason": reason,
            "sources": [f"{s['source']} p{s['page']}" for s in out["sources"]],
            "steps": out["steps"],
        }
        rows.append(row)
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        mark = "OK " if correct else "BAD"
        print(f"[{i}/{len(questions)}] {mark} {latency:5.1f}s  {q['question'][:70]}")
        if args.sleep:
            time.sleep(args.sleep)

    final_path = RESULTS_DIR / f"{args.mode}_{stamp}.jsonl"
    out_path.replace(final_path)  # finished: drop the .partial marker
    out_path = final_path

    answerable = [r for r in rows if r["type"] != "unanswerable"]
    unans = [r for r in rows if r["type"] == "unanswerable"]
    hits = [r["hit"] for r in answerable if r["hit"] is not None]
    lat = sorted(r["latency_s"] for r in rows)
    pct = lambda xs: round(100 * sum(xs) / len(xs), 1) if xs else None  # noqa: E731
    summary = {
        "timestamp": stamp,
        "mode": args.mode,
        "n": len(rows),
        "accuracy_answerable_%": pct([r["correct"] for r in answerable]),
        "hit_at_k_%": pct(hits),
        "correct_refusal_%": pct([r["correct"] for r in unans]),
        "overall_%": pct([r["correct"] for r in rows]),
        "latency_mean_s": round(statistics.mean(lat), 2) if lat else None,
        "latency_p95_s": lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else None,
    }
    by_type = {}
    for r in rows:
        by_type.setdefault(r["type"] or "other", []).append(r["correct"])

    print("\nSUMMARY")
    for k, v in summary.items():
        print(f"  {k:24} {v}")
    print("  accuracy by type:")
    for t, xs in sorted(by_type.items()):
        print(f"    {t:20} {pct(xs)}%  (n={len(xs)})")
    print(f"\nDetails: {out_path}")

    summary_csv = RESULTS_DIR / "summary.csv"
    new = not summary_csv.exists()
    with summary_csv.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary))
        if new:
            w.writeheader()
        w.writerow(summary)


if __name__ == "__main__":
    main()
