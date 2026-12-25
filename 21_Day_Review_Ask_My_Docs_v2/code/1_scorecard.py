"""Day 21, script 1: the Ask My Docs scorecard, Week 2 against v2.

Runs every check from ask_my_docs/scorecard.py that needs no LLM, twice:

    Week 2   Ask My Docs v1.6 (Day 14): hybrid + rerank -> parents, nothing from Week 3
    v2       Ask My Docs v2.0: tables as rows, image descriptions, follow-up detection,
             answer checks, computed citations and validated JSON (Days 15-20)

Both on one index of every course document: data/, data/tables/ and data/images/.
Each run is saved to .cache/scorecards/.

Run from the repo root:
    python 21_Day_Review_Ask_My_Docs_v2/code/1_scorecard.py
    python 21_Day_Review_Ask_My_Docs_v2/code/1_scorecard.py --save-baseline    (v2 -> data/eval/scorecard_baseline.json)
    python 21_Day_Review_Ask_My_Docs_v2/code/1_scorecard.py --llm              (v2 also answers 62 questions with your LLM)
    python 21_Day_Review_Ask_My_Docs_v2/code/1_scorecard.py --llm --judge      (and the LLM judge grades them)
"""

import argparse

from ask_my_docs import config
from ask_my_docs.scorecard import BASELINE, V2, WEEK2, run, run_llm, save, table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-baseline", action="store_true", help=f"save the v2 run as {BASELINE.name}")
    parser.add_argument("--llm", action="store_true", help="also evaluate answers from your LLM (62 calls)")
    parser.add_argument("--judge", action="store_true", help="with --llm, also grade with the LLM judge")
    args = parser.parse_args()

    print("\nAsk My Docs scorecard: every eval set from Weeks 1-3, no LLM\n")
    week2, v2 = run(WEEK2), run(V2)
    if args.llm:
        print(f"   v2: 62 answers from {config.LLM_MODEL}" + (" + judge" if args.judge else ""))
        v2.metrics += run_llm(V2, judge=args.judge)
    print()
    print(table([week2, v2], ["Week 2", "v2"]))
    print("\n↑ higher is better, ↓ lower is better · - = the feature doesn't exist in that version")
    for name, r in (("Week 2", week2), ("v2", v2)):
        i = r.info
        print(f"{name:<7} {i['documents']} documents · retrieval {i['retrieval ms (median)']} ms (median) · "
              f"context {i['context characters (mean)']:,} characters (mean) · whole run {i['seconds']} s")
    for r in (week2, v2):
        save(r)
    print("\nSaved both runs to .cache/scorecards/")
    if args.save_baseline:
        save(v2, BASELINE)
        print(f"Saved the v2 run as the baseline: {BASELINE.relative_to(config.REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
