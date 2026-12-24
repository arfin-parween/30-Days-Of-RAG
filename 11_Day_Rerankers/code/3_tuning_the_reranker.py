"""Two knobs: how many candidates to rerank, and which reranker model.

Run:  python 3_tuning_the_reranker.py          (small models, about 350 MB to download)
      python 3_tuning_the_reranker.py --big    (also BAAI/bge-reranker-base, about 1 GB)
"""

import statistics
import sys
import time

from ask_my_docs import config
from ask_my_docs.evaluate import is_hit, load_eval_set
from ask_my_docs.hybrid import HybridStore
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import attach_catalog
from ask_my_docs.rerank import RerankStore, cross_encoder
from ask_my_docs.vectorstore import ChromaStore

documents = attach_catalog(load_folder(config.DATA_DIR))
store = ChromaStore(name="data-day11")
store.sync(documents, quiet=True)
items = load_eval_set(documents) + load_eval_set(documents, config.EVAL_DIR / "exact_terms.jsonl")
hybrid = HybridStore(store, "hybrid")


def run(retriever):
    ranks, times = [], []
    for item in items:
        start = time.perf_counter()
        hits = retriever.search(item["question"], 3)
        times.append(time.perf_counter() - start)
        ranks.append(next((r for r, (c, _) in enumerate(hits, start=1) if is_hit(c, item)), None))
    hit1 = sum(r == 1 for r in ranks) / len(ranks)
    hit3 = sum(r is not None for r in ranks) / len(ranks)
    return hit1, hit3, statistics.median(times) * 1000


print(f"{len(items)} questions (both eval sets), hybrid first stage\n")
print("1. How many candidates to rerank")
print(f"   {'candidates':<12} {'hit@1':>6} {'hit@3':>6} {'ms/question':>12}")
cross_encoder()
for candidates in (3, 5, 10, 20, 34):
    hit1, hit3, ms = run(RerankStore(hybrid, candidates=candidates))
    print(f"   {candidates:<12} {hit1:>6.0%} {hit3:>6.0%} {ms:>12.0f}")

models = ["Xenova/ms-marco-MiniLM-L-6-v2", "Xenova/ms-marco-MiniLM-L-12-v2", "jinaai/jina-reranker-v1-tiny-en"]
if "--big" in sys.argv:
    models.append("BAAI/bge-reranker-base")
print(f"\n2. Which reranker (20 candidates)")
print(f"   {'model':<34} {'hit@1':>6} {'hit@3':>6} {'ms/question':>12}")
for model in models:
    cross_encoder(model)  # download and load before timing
    hit1, hit3, ms = run(RerankStore(hybrid, model=model))
    print(f"   {model:<34} {hit1:>6.0%} {hit3:>6.0%} {ms:>12.0f}")
