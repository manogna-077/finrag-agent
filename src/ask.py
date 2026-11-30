"""Ask a question from the command line.

Usage:
    python -m src.ask "What was Infosys's revenue in FY24?"                 # agent (default)
    python -m src.ask "Compare TCS and Infosys attrition in FY24" --mode agent
    python -m src.ask "What risks does HDFC Bank mention?" --mode dense     # baseline
"""
import argparse

MODES = ["agent", "hybrid_rerank", "hybrid", "dense"]


def run(question: str, mode: str) -> dict:
    if mode == "agent":
        from src.agent.graph import run_agent

        return run_agent(question)
    from src.rag import answer

    return answer(question, mode=mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--mode", choices=MODES, default="agent")
    args = ap.parse_args()

    out = run(args.question, args.mode)
    print("\nSTEPS")
    for s in out["steps"]:
        print("  - " + s)
    print("\nANSWER\n" + out["answer"].strip())
    print("\nSOURCES")
    for i, h in enumerate(out["sources"], 1):
        print(f"  [{i}] {h['source']}  page {h['page']}  ({h['type']})")


if __name__ == "__main__":
    main()
