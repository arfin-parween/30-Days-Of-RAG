"""Day 21, script 3: every question Ask My Docs v2 still gets wrong, check by check.

A scorecard says how often. This says which questions, and what happened, so you
can decide what kind of problem each one is: the retriever, the question, the
document or the eval set itself.

Reads the failures saved in data/eval/scorecard_baseline.json (1_scorecard.py
--save-baseline writes it), or runs the scorecard if there is no baseline yet.

Run from the repo root:
    python 21_Day_Review_Ask_My_Docs_v2/code/3_what_still_fails.py
"""

from ask_my_docs.scorecard import BASELINE, V2, load, run


def main() -> None:
    result = load() if BASELINE.exists() else run(V2)
    print(f"\nAsk My Docs v{result.version}: what still fails\n")
    seen = set()
    for metric in result.metrics:
        new = [line for line in metric.failures if line not in seen]  # hit@3 misses are also hit@1 misses
        if not new:
            continue
        seen.update(new)
        print(f"{metric.key}  ({metric.value}/{metric.n})")
        for line in new:
            print(f"   {line}")
        print()
    print(f"{len(seen)} failures in all")


if __name__ == "__main__":
    main()
