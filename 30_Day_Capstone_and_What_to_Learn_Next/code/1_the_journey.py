"""Day 30, script 1: the whole course in one scorecard. No LLM.

Runs Day 21's scorecard three times, on the same documents and the same eval sets:

    week1   Ask My Docs v1 (Day 7): recursive chunks of 500 characters, vectors only
    week2   v1.6 (Day 14): + hybrid search, reranker, parent sections with context
    v2      v2.0 (Day 21): + tables, image descriptions, follow-ups, answer checks, citations

Week 4 (frameworks, graphs, agents, MCP, caching, tracing, security, deployment) changed
how the app runs, not what it retrieves, so its numbers are the v2 column, plus the
security scorecard (Day 28) and the API tests (Day 29).

Run from the repo root:
    python 30_Day_Capstone_and_What_to_Learn_Next/code/1_the_journey.py
"""

import json

from ask_my_docs import config
from ask_my_docs.scorecard import V2, WEEK1, WEEK2, run, table

RESULTS = config.CACHE_DIR / "day30_journey.json"  # for the chart
SETUPS = [(WEEK1, "Week 1"), (WEEK2, "Week 2"), (V2, "Week 3")]


def main() -> None:
    print("\nThe same 12 eval files, three versions of Ask My Docs:\n")
    runs = [run(setup) for setup, _ in SETUPS]
    print("\n" + table(runs, [label for _, label in SETUPS]))
    print("\n" + "   ".join(f"{label}: retrieval {r.info['retrieval ms (median)']} ms, "
                             f"{r.info['context characters (mean)']:,} characters of context"
                             for (_, label), r in zip(SETUPS, runs)))
    print("(timings depend on your machine)")

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps([{"label": label, "metrics": {m.key: [m.value, m.n, m.higher_is_better] for m in r.metrics},
                                    "info": r.info} for (_, label), r in zip(SETUPS, runs)], indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
