"""The Week 2 scorecard: every retrieval step from Days 8-13, on all three eval sets.

Each row adds one technique to the row above it, so you can see what each
one bought and what it cost. Results are saved to .cache/scorecards/.

Run:  python 1_scorecard.py

Day 12's rewrites need an LLM, so the "+ rewrite" row uses the hand-written
rewrites from data/eval/messy_questions.jsonl (messy questions only; the
other questions are searched as typed).
"""

import json
import statistics
import time
from datetime import datetime

from ask_my_docs import config
from ask_my_docs.evaluate import is_hit, load_eval_set
from ask_my_docs.hybrid import HybridStore
from ask_my_docs.index import Index
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import attach_catalog
from ask_my_docs.parents import ParentStore
from ask_my_docs.query import QueryStore
from ask_my_docs.rerank import RerankStore, cross_encoder
from ask_my_docs.vectorstore import ChromaStore

K = 3
documents = attach_catalog(load_folder(config.DATA_DIR))
eval_sets = {
    "week1": load_eval_set(documents),
    "exact": load_eval_set(documents, config.EVAL_DIR / "exact_terms.jsonl"),
    "messy": load_eval_set(documents, config.EVAL_DIR / "messy_questions.jsonl"),
}
rewrites = {i["question"]: i["rewrite"] for i in eval_sets["messy"]}
cross_encoder()


def chroma(chunker):
    store = ChromaStore(chunker, name="data-day14")
    store.sync(documents, quiet=True)
    return store


def hand_rewrite(question, strategy):
    return [rewrites.get(question, question)]


def parents(rerank=True):
    p = ParentStore(RerankStore(HybridStore(chroma("children-200-contextual-of-sections")), enabled=rerank))
    p.sync(documents, quiet=True)
    return p


week1_index = Index.build(documents, "recursive-500", name="day14")  # built here, so its message comes first

ladder = [
    ("Week 1: numpy, vector, recursive-500", "Day 7", lambda: week1_index),
    ("+ vector database (Chroma)", "Day 8", lambda: chroma("recursive-500")),
    ("+ hybrid search (BM25 + RRF)", "Day 10", lambda: HybridStore(chroma("recursive-500"))),
    ("+ reranker (top 20)", "Day 11", lambda: RerankStore(HybridStore(chroma("recursive-500")))),
    ("+ parents & contextual children", "Day 13", lambda: parents()),
    ("+ rewrite (messy questions only)", "Day 12", lambda: QueryStore(parents(), "rewrite", hand_rewrite)),
]


def run(retriever):
    out = {}
    for name, items in eval_sets.items():
        ranks, times, sizes = [], [], []
        for item in items:
            start = time.perf_counter()
            hits = retriever.search(item["question"], K)
            times.append(time.perf_counter() - start)
            ranks.append(next((r for r, (c, _) in enumerate(hits, start=1) if is_hit(c, item)), None))
            sizes.append(sum(len(c.text) for c, _ in hits))
        out[name] = {"ranks": ranks, "times": times, "sizes": sizes}
    return out


def summary(results, names):
    ranks = [r for n in names for r in results[n]["ranks"]]
    times = [t for n in names for t in results[n]["times"]]
    sizes = [s for n in names for s in results[n]["sizes"]]
    return {
        "hit@1": sum(r == 1 for r in ranks) / len(ranks),
        "hit@3": sum(r is not None for r in ranks) / len(ranks),
        "ms": statistics.median(times) * 1000,
        "context": statistics.mean(sizes),
    }


total = sum(len(i) for i in eval_sets.values())
print(f"\nAsk My Docs retrieval, k = {K}. hit@1 per eval set, then all {total} questions together.\n")
print(f"{'':<38}{'Week 1':>7}{'exact':>7}{'messy':>7}   {'hit@1':>6}{'hit@3':>6}{'ms':>7}{'context':>9}")
print(f"{'':<38}{'(33)':>7}{'(16)':>7}{'(12)':>7}   {'(all 61)':>12}")
print("-" * 98)
report = []
for label, day, make in ladder:
    results = run(make())
    per_set = {n: summary(results, [n])["hit@1"] for n in eval_sets}
    overall = summary(results, list(eval_sets))
    report.append({"step": label, "day": day, "hit@1_per_set": per_set, **overall})
    print(f"{label:<38}" + "".join(f"{per_set[n]:>7.0%}" for n in eval_sets)
          + f"   {overall['hit@1']:>6.0%}{overall['hit@3']:>6.0%}{overall['ms']:>7.0f}{overall['context']:>9,.0f}")
print("\nms = median retrieval time per question; context = characters sent to the LLM (top 3, average)")

out = config.CACHE_DIR / "scorecards"
out.mkdir(parents=True, exist_ok=True)
path = out / f"{datetime.now():%Y%m%d-%H%M%S}-week2-ladder.json"
path.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(f"Saved to .cache/scorecards/{path.name}")
