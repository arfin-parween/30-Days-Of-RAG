"""Day 23, script 2: the knowledge graph of the course documents, checked and explored.

data/graph/zentrova_graph.json is written by hand: entities (with a type and aliases)
and triples (subject, relation, object, and the section the fact comes from). Like
the handwritten image descriptions of Day 20, it is the upper bound: what retrieval
gets from a graph with no extraction mistakes.

This script:
1. validates it: every triple's section exists, and its subject and object appear there
2. counts entities by type and finds the hubs (the most connected entities)
3. shows one entity's neighbourhood and the path between two entities
4. finds communities: groups of entities more connected to each other than to the rest
5. with --llm: asks your LLM to extract triples from every section (cached), keeps only
   those whose ends appear in the section, and compares them with the handwritten graph

Run from the repo root:
    python 23_Day_GraphRAG_and_Knowledge_Graphs/code/2_build_the_graph.py
    python 23_Day_GraphRAG_and_Knowledge_Graphs/code/2_build_the_graph.py --entity Lisbon
    python 23_Day_GraphRAG_and_Knowledge_Graphs/code/2_build_the_graph.py --llm
"""

import argparse
from collections import Counter

from ask_my_docs.graph import KnowledgeGraph, _norm, extract_with_llm, section_chunks
from ask_my_docs.scorecard import V2, load_documents


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entity", default="Marta Sousa", help="whose neighbourhood to show")
    parser.add_argument("--path", nargs=2, default=["dogs", "Marta Sousa"], metavar=("FROM", "TO"))
    parser.add_argument("--llm", action="store_true", help="also extract triples with your LLM")
    args = parser.parse_args()

    documents = load_documents(V2)
    graph = KnowledgeGraph.load()
    sources = {(t.source, t.section) for t in graph.triples}
    print(f"\n🕸️  {len(graph.entities)} entities, {len(graph.triples)} triples, "
          f"from {len(sources)} sections of {len({s for s, _ in sources})} documents")

    problems = graph.validate(documents)
    print(f"{'✅' if not problems else '⚠️ '} validation: {len(problems)} problems")
    for problem in problems:
        print(f"   {problem}")

    types = Counter(e["type"] for e in graph.entities.values())
    print("\nEntities by type: " + ", ".join(f"{t} {n}" for t, n in types.most_common()))
    hubs = sorted(graph.touching, key=lambda e: -len(graph.touching[e]))[:6]
    print("Hubs (most facts): " + ", ".join(f"{e} {len(graph.touching[e])}" for e in hubs))

    print(f"\nEverything the graph knows about {args.entity}:")
    for t in graph.touching[args.entity]:
        print(f"   {t.text():<62} {t.label()}")

    start, goal = args.path
    chain = graph.path(start, goal)
    print(f"\nPath from {start} to {goal}: {len(chain)} hops")
    for t in chain:
        print(f"   {t.text():<62} {t.label()}")

    print("\nCommunities (label propagation, 3+ entities):")
    for n, group in enumerate([g for g in graph.communities() if len(g) >= 3], start=1):
        print(f"   {n}. ({len(group)}) {', '.join(group[:9])}{', …' if len(group) > 9 else ''}")

    if args.llm:
        sections = section_chunks(documents)
        handwritten = {(_norm(t.subject), _norm(t.object)) for t in graph.triples}
        extracted, matched = [], 0
        print(f"\n🤖 extracting triples from {len(sections)} sections with your LLM (cached)...")
        for chunk in sections.values():
            triples = extract_with_llm(chunk)
            extracted += triples
            matched += sum((_norm(t.subject), _norm(t.object)) in handwritten for t in triples)
        print(f"   {len(extracted)} grounded triples (both ends in the section)")
        print(f"   {matched} have the same subject and object as a handwritten triple")
        for t in extracted[:8]:
            print(f"   {t.text():<62} {t.label()}")


if __name__ == "__main__":
    main()
