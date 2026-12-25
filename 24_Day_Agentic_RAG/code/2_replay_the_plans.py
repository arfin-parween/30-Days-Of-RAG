"""Day 24, script 2: what an agent's extra steps buy, and what they cost, measured without an LLM.

data/eval/agent_plans.jsonl has a handwritten plan for each of the 17 Day 23 questions:
the actions a good agent would take ("search: keyboard and mouse", then "search:
Ledgerly expense deadline"). Replaying them through the real tools shows what the agent
would retrieve if its LLM planned that well: the upper bound, like Day 23's handwritten graph.

Compared with:
- v2              one search, top 3 sections, one LLM call (Day 21)
- v2 + graph      one search plus the graph's sections or facts, one LLM call (Day 23)
- agent (plans)   the plan's searches and lookups, one LLM call per step plus one to answer

"LLM reads" counts every character sent to the LLM across all calls. An agent sends its
growing scratchpad at every step, so it reads its early observations again and again.

Run from the repo root:
    python 24_Day_Agentic_RAG/code/2_replay_the_plans.py
"""

import json
import statistics

from ask_my_docs import config
from ask_my_docs.agent import ReplayPolicy, run_agent
from ask_my_docs.graph import GraphStore, KnowledgeGraph, found, load_graph_questions
from ask_my_docs.metadata import CURRENT_ONLY
from ask_my_docs.prompt import PROMPTS, build_context, build_prompt
from ask_my_docs.scorecard import V2, build_index, load_documents, search

PLANS = config.EVAL_DIR / "agent_plans.jsonl"
RESULTS = config.CACHE_DIR / "day24_agent.json"  # for the chart


def one_call_chars(question: str, hits) -> int:
    """What a one-shot pipeline sends: prompt v3 plus the numbered context and the question."""
    return len(PROMPTS["v3"]) + len(build_prompt(build_context(hits, numbered=True), question))


def main() -> None:
    documents = load_documents(V2)
    index = build_index(V2, documents)
    graph = KnowledgeGraph.load()
    with_graph = GraphStore(index, graph, documents)
    questions = load_graph_questions(documents)
    plans = {p["question"]: p["plan"] for p in map(json.loads, PLANS.read_text(encoding="utf-8").splitlines())}

    rows = {name: {"multi": 0, "got": 0, "wanted": 0, "calls": [], "tools": [], "context": [], "reads": []}
            for name in ("v2", "v2 + graph", "agent (plans)")}
    print("\nPer question (multi-hop: sections needed; global: items or sections):\n")
    print(f"   {'':<64}{'v2':>7}{'+graph':>8}{'agent':>7}  agent steps")
    for q in questions:
        cells = []
        for name in rows:
            if name == "agent (plans)":
                run = run_agent(q["question"], index, graph, policy=ReplayPolicy(plans[q["question"]]))
                hits, calls, tools, reads = run.sources, run.llm_calls, run.tool_calls, run.prompt_chars
                context = sum(len(s.observation) for s in run.steps)
            else:
                hits = search(index, q["question"]) if name == "v2" else \
                    with_graph.search(q["question"], where=CURRENT_ONLY)
                calls, tools, reads = 1, 1, one_call_chars(q["question"], hits)
                context = sum(len(c.text) for c, _ in hits)
            got, r = found(q, hits), rows[name]
            if q["type"] == "multi-hop":
                r["multi"] += len(got) == len(q["wanted"])
            else:
                r["got"], r["wanted"] = r["got"] + len(got), r["wanted"] + len(q["wanted"])
            r["calls"].append(calls)
            r["tools"].append(tools)
            r["context"].append(context)
            r["reads"].append(reads)
            cells.append(f"{len(got)}/{len(q['wanted'])}")
        steps = " → ".join(f"{t}" for t, _ in plans[q["question"]]) + " → answer"
        print(f"   {q['question'][:62]:<64}{cells[0]:>7}{cells[1]:>8}{cells[2]:>7}  {steps}")

    hops = sum(q["type"] == "multi-hop" for q in questions)
    print(f"\n{'':<16}{'multi-hop':>11}{'global':>14}{'LLM calls':>11}{'tool calls':>12}"
          f"{'context':>10}{'LLM reads':>11}")
    print(f"{'':<16}{'complete':>11}{'found':>14}{'(mean)':>11}{'(mean)':>12}{'(chars)':>10}{'(chars)':>11}")
    summary = {}
    for name, r in rows.items():
        mean = {key: statistics.mean(r[key]) for key in ("calls", "tools", "context", "reads")}
        summary[name] = {"multi": [r["multi"], hops], "global": [r["got"], r["wanted"]],
                         **{key: round(value, 2) for key, value in mean.items()}}
        multi, glob = f"{r['multi']}/{hops}", f"{r['got']}/{r['wanted']}"
        print(f"{name:<16}{multi:>11}{glob:>14}{mean['calls']:>11.1f}{mean['tools']:>12.1f}"
              f"{round(mean['context']):>10,}{round(mean['reads']):>11,}")

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
