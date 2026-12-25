"""Day 21, script 2: did my change make anything worse?

Runs the scorecard for v2 with your changes, compares every number with the
baseline in data/eval/scorecard_baseline.json, and lists what got worse, with
the questions that flipped. Exits with code 1 if anything did, so it can stop a
merge or a deploy (Day 29 runs it in CI).

Run from the repo root:
    python 21_Day_Review_Ask_My_Docs_v2/code/2_regression_gate.py                  (v2 as it is: should pass)
    python 21_Day_Review_Ask_My_Docs_v2/code/2_regression_gate.py --no-rerank      (what if we drop the reranker?)
    python 21_Day_Review_Ask_My_Docs_v2/code/2_regression_gate.py --gate -9        (turn on the off-topic gate)
    python 21_Day_Review_Ask_My_Docs_v2/code/2_regression_gate.py --chunker recursive-500   (Week 1 chunks, no parents)
    python 21_Day_Review_Ask_My_Docs_v2/code/2_regression_gate.py --tolerance 1    (allow one question per metric to flip)
"""

import argparse
import sys
from pathlib import Path

from ask_my_docs.chunkers import CHUNKERS
from ask_my_docs.conversation import STRATEGIES
from ask_my_docs.images import MODES
from ask_my_docs.scorecard import BASELINE, V2, compare, load, run, save, table, with_changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-rerank", action="store_true", help="switch the reranker off")
    parser.add_argument("--chunker", choices=list(CHUNKERS), help="plain chunks instead of children -> parents")
    parser.add_argument("--no-tables", action="store_true", help="tables as plain text (before Day 19)")
    parser.add_argument("--describe", choices=MODES, help="how images become text")
    parser.add_argument("--memory", choices=[s for s in STRATEGIES if s != "condense"], help="follow-up strategy")
    parser.add_argument("--gate", type=float, help="refuse below this reranker score")
    parser.add_argument("--tolerance", type=int, default=0, help="questions per metric allowed to get worse")
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    args = parser.parse_args()

    changes = {}
    if args.no_rerank:
        changes["rerank"] = False
    if args.chunker:
        changes.update(chunker=args.chunker, parents=False)
    if args.no_tables:
        changes["tables"] = False
    if args.describe:
        changes["describe"] = args.describe
    if args.memory:
        changes["memory"] = args.memory
    if args.gate is not None:
        changes["gate"] = args.gate

    baseline = load(args.baseline)
    setup = with_changes(baseline.setup, "candidate", **changes)
    print(f"\nBaseline: {args.baseline.name} (v{baseline.version}, {baseline.date[:10]})")
    print(f"Changed:  {', '.join(setup.changes(baseline.setup)) or 'nothing'}\n")
    now = run(setup)
    save(now)

    result = compare(now, baseline, args.tolerance)
    marks = {c.metric.key: {"worse": "  ▼ worse", "better": "  ▲ better", "new eval set": "  ? eval set changed"}
             .get(c.status, "") for c in result}
    print()
    print(table([baseline, now], ["baseline", "now"], marks))
    b, n = baseline.info, now.info
    print(f"\ncost: retrieval {b['retrieval ms (median)']} -> {n['retrieval ms (median)']} ms (median) · context "
          f"{b['context characters (mean)']:,} -> {n['context characters (mean)']:,} characters (mean)"
          "  (timings depend on your machine: shown, never compared)")

    worse = [c for c in result if c.status == "worse"]
    for c in worse:
        new = [f for f in c.metric.failures if f not in c.before.failures]
        if new:
            print(f"\n▼ {c.metric.key}: newly failing")
            for line in new[:5]:
                print(f"   {line}")
            if len(new) > 5:
                print(f"   … and {len(new) - 5} more")
    better = sum(c.status == "better" for c in result)
    print()
    if worse:
        print(f"❌ {len(worse)} metric{'s' if len(worse) != 1 else ''} worse than the baseline"
              f" ({better} better). Exit code 1.")
        sys.exit(1)
    print(f"✅ nothing worse than the baseline ({better} better)"
          + (f", tolerance {args.tolerance} question{'s' if args.tolerance != 1 else ''}" if args.tolerance else ""))


if __name__ == "__main__":
    main()
