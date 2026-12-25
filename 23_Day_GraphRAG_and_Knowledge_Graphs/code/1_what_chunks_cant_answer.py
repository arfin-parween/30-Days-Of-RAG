"""Day 23, script 1: the questions Ask My Docs v2 can't fully answer from its top 3 sections.

Two kinds, in data/eval/graph_questions.jsonl:
- multi-hop: the answer needs two facts from two sections ("Who do I tell if I bring
  my dog to the Lisbon office?": Office Pets says tell the office manager, the office
  directory says who that is). Counted as complete when both sections are retrieved.
- global: the answer is spread over many sections ("Which tools does Zentrova use?").
  Counted as the share of the wanted items or sections that are in the context.

No LLM: we check the context the LLM would get. If what it needs isn't there, no prompt fixes it.

Run from the repo root:
    python 23_Day_GraphRAG_and_Knowledge_Graphs/code/1_what_chunks_cant_answer.py
"""

from ask_my_docs.graph import found, load_graph_questions
from ask_my_docs.scorecard import V2, build_index, load_documents, search


def main() -> None:
    documents = load_documents(V2)
    index = build_index(V2, documents)
    questions = load_graph_questions(documents)

    print("\nMulti-hop questions: both sections in the top 3?\n")
    complete = 0
    for q in [q for q in questions if q["type"] == "multi-hop"]:
        got = found(q, search(index, q["question"]))
        complete += len(got) == len(q["wanted"])
        mark = "✅" if len(got) == len(q["wanted"]) else "❌"
        print(f"{mark} {len(got)}/{len(q['wanted'])}  {q['question']}")
        for w in q["wanted"]:
            if w not in got:
                print(f"         missing: {w}  ({q['why']})")
    hops = sum(q["type"] == "multi-hop" for q in questions)
    print(f"\n{complete}/{hops} multi-hop questions have both sections\n")

    print("Global questions: how much of the answer is in the top 3?\n")
    for q in [q for q in questions if q["type"] == "global"]:
        for k in (3, 6):
            got = found(q, search(index, q["question"], k))
            print(f"   k={k}  {len(got):>2}/{len(q['wanted']):<2} {q['question']}")
        print(f"          missing at k=6: {', '.join(w for w in q['wanted'] if w not in got) or 'nothing'}\n")


if __name__ == "__main__":
    main()
