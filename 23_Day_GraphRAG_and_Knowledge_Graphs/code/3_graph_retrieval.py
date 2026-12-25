"""Day 23, script 3: does the knowledge graph help retrieval, and what does it cost?

Four setups on the questions of data/eval/graph_questions.jsonl:
- v2 top 3          Ask My Docs v2, as on Day 21
- v2 top 6          more sections, no graph: the cheap thing to try first
- v2 + graph        v2's top 3, then up to 2 sections reached through the graph from the
                    entities the question mentions; a global question gets the graph facts
                    it asks for (every tool, everything about Lisbon) as one more chunk
- graph facts only  the facts chunk alone, no sections (global questions only)

Then the 61 questions of Weeks 1-2 with v2 + graph: the graph only appends, so their
hit@3 can't drop, but every extra section makes the prompt longer. We measure by how much.

Run from the repo root:
    python 23_Day_GraphRAG_and_Knowledge_Graphs/code/3_graph_retrieval.py
    python 23_Day_GraphRAG_and_Knowledge_Graphs/code/3_graph_retrieval.py --extra 3
"""

import argparse
import json
import statistics

from ask_my_docs import config
from ask_my_docs.evaluate import is_hit, load_eval_set
from ask_my_docs.graph import GraphStore, KnowledgeGraph, facts_chunk, found, load_graph_questions
from ask_my_docs.metadata import CURRENT_ONLY
from ask_my_docs.scorecard import V2, build_index, load_documents, search

RESULTS = config.CACHE_DIR / "day23_graph.json"  # for the chart


def chars(hits) -> int:
    return sum(len(c.text) for c, _ in hits)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra", type=int, default=2, help="sections the graph may add")
    args = parser.parse_args()

    documents = load_documents(V2)
    index = build_index(V2, documents)
    graph = KnowledgeGraph.load()
    with_graph = GraphStore(index, graph, documents, extra=args.extra)
    questions = load_graph_questions(documents)
    setups = {"v2 top 3": lambda q: search(index, q),
              "v2 top 6": lambda q: search(index, q, 6),
              "v2 + graph": lambda q: with_graph.search(q, where=CURRENT_ONLY)}

    results = {"multi-hop": {}, "global": {}, "sizes": {}}
    print(f"\n{'':<14}{'multi-hop: both sections':>26}{'global: items and sections':>28}{'context chars':>15}")
    for name, retrieve in setups.items():
        complete, got_all, wanted_all, sizes = 0, 0, 0, []
        for q in questions:
            hits = retrieve(q["question"])
            got = found(q, hits)
            sizes.append(chars(hits))
            if q["type"] == "multi-hop":
                complete += len(got) == len(q["wanted"])
            else:
                got_all, wanted_all = got_all + len(got), wanted_all + len(q["wanted"])
                results["global"].setdefault(q["question"], {})[name] = [len(got), len(q["wanted"])]
        hops = sum(q["type"] == "multi-hop" for q in questions)
        results["multi-hop"][name] = [complete, hops]
        results["sizes"][name] = round(statistics.mean(sizes))
        print(f"{name:<14}{f'{complete}/{hops}':>26}{f'{got_all}/{wanted_all} ({got_all / wanted_all:.0%})':>28}"
              f"{round(statistics.mean(sizes)):>15,}")

    print("\nGlobal questions, one by one:")
    for q in [q for q in questions if q["type"] == "global"]:
        wanted = graph.global_facts(q["question"])
        alone = found(q, [(facts_chunk(*wanted), 0.0)]) if wanted else []
        row = results["global"][q["question"]]
        row["graph facts only"] = [len(alone), len(q["wanted"])]
        cells = "  ".join(f"{name} {got}/{n}" for name, (got, n) in row.items())
        print(f"   {q['question']}\n      {cells}")
        if wanted:
            print(f"      graph: {wanted[0]}, {len(wanted[1])} facts; still missing: "
                  + (", ".join(w for w in q["wanted"] if w not in alone) or "nothing"))

    print("\nWhat the graph added to one question:")
    q = questions[0]["question"]
    hits = with_graph.search(q, where=CURRENT_ONLY)
    print(f"   {q}")
    for n, ((chunk, _), info) in enumerate(zip(hits, with_graph.explain[0]), start=1):
        print(f"   [{n}] {'graph ' + info['graph'] if 'graph' in info else 'v2':<52} {chunk.label()}")

    print("\nThe 61 questions of Weeks 1-2 (the graph only appends sections):")
    sets = ("ask_my_docs_eval", "exact_terms", "messy_questions")
    items = [i for f in sets for i in load_eval_set(documents, config.EVAL_DIR / f"{f}.jsonl")]
    for name in ("v2 top 3", "v2 + graph"):
        hit3, sizes, added = 0, [], 0
        for item in items:
            hits = setups[name](item["question"])
            hit3 += any(is_hit(c, item) for c, _ in hits[:3])
            sizes.append(chars(hits))
            added += len(hits) > 3
        results["sizes"][f"61 {name}"] = round(statistics.mean(sizes))
        note = f"   graph added sections to {added}/61" if name != "v2 top 3" else ""
        print(f"   {name:<12} hit@3 {hit3}/61   context {round(statistics.mean(sizes)):>6,} characters{note}")

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
