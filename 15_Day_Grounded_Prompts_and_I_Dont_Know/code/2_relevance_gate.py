"""Can the reranker's score tell answerable questions from unanswerable ones?

On Day 7 a cosine-similarity threshold couldn't. A cross-encoder reads the
question and the chunk together, so its score should be a better judge of
"does this chunk answer the question". This script checks, for every eval
question, the reranker's score for the best chunk (Ask My Docs v1.6 retriever).

Run:  python 2_relevance_gate.py

No LLM needed. Scores are saved to .cache/day15_gate.json for the chart.
"""

import json
import statistics

from ask_my_docs import config
from ask_my_docs.evaluate import UNANSWERABLE_HARD, load_eval_set, load_unanswerable
from ask_my_docs.grounding import relevance
from ask_my_docs.hybrid import HybridStore
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import CURRENT_ONLY, attach_catalog
from ask_my_docs.parents import ParentStore
from ask_my_docs.rerank import RerankStore
from ask_my_docs.vectorstore import ChromaStore

documents = attach_catalog(load_folder(config.DATA_DIR))
index = ParentStore(RerankStore(HybridStore(ChromaStore("children-200-contextual-of-sections", name="data"))))
index.sync(documents, quiet=True)

answerable = [i for name in ("ask_my_docs_eval", "exact_terms", "messy_questions")
              for i in load_eval_set(documents, config.EVAL_DIR / f"{name}.jsonl")]
hard = load_unanswerable(UNANSWERABLE_HARD)
groups = {  # name: (questions, should the gate let them through?)
    "answerable, as typed": ([i["question"] for i in answerable], True),
    "answerable, messy rewritten": ([i.get("rewrite", i["question"]) for i in answerable], True),
    "off-topic": ([i["question"] for i in load_unanswerable()], False),
    "near miss": ([i["question"] for i in hard if i["kind"] == "near_miss"], False),
    "false premise": ([i["question"] for i in hard if i["kind"] == "false_premise"], True),  # should be corrected
    "partly answerable": ([i["question"] for i in hard if i["kind"] == "partial"], True),    # answer the known half
}

scores, cosines = {}, {}
for name, (questions, _) in groups.items():
    scores[name], cosines[name] = [], []
    for q in questions:
        hits = index.search(q, config.TOP_K, where=CURRENT_ONLY)
        scores[name].append(relevance(index))
        cosines[name].append(hits[0][1])

print("\nBest chunk per question: reranker score (Day 11) and cosine similarity (Day 7)\n")
print(f"{'':<30}{'n':>3}   {'reranker: min':>13}{'median':>8}{'max':>7}   {'cosine: min':>11}{'max':>7}")
for name, values in scores.items():
    print(f"{name:<30}{len(values):>3}   {min(values):>13.2f}{statistics.median(values):>8.2f}{max(values):>7.2f}"
          f"   {min(cosines[name]):>11.3f}{max(cosines[name]):>7.3f}")


def refused(name, threshold):
    return sum(s < threshold for s in scores[name])


print("\nWhat a gate would refuse: questions whose best chunk scores below min_relevance\n")
print(f"{'':<15}{'should answer':^34}  {'should refuse':^22}  {'should answer or correct':^34}")
print(f"{'min_relevance':<15}{'as typed':>12}{'rewritten':>12}{'':>10}  {'off-topic':>11}{'near miss':>11}  "
      f"{'false premise':>15}{'partly':>10}")
for t in (-10, -9, -8, -7, -6, -5, -4, -3, -2, 0):
    row = [f"{refused(n, t)}/{len(scores[n])}" for n in scores]
    print(f"{t:<15}{row[0]:>12}{row[1]:>12}{'':>10}  {row[2]:>11}{row[3]:>11}  {row[4]:>15}{row[5]:>10}")

path = config.CACHE_DIR / "day15_gate.json"
path.write_text(json.dumps({"scores": scores, "should_pass": {n: g[1] for n, g in groups.items()}}, indent=1),
                encoding="utf-8")
print(f"\nSaved to .cache/{path.name}")
