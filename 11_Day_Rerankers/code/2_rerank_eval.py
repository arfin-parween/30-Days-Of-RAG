"""Does reranking help, and what does it cost? Both eval sets, four setups.

Latency is measured one question at a time, like a real user asking.

Run:  python 2_rerank_eval.py
"""

import statistics
import time

from ask_my_docs import config
from ask_my_docs.evaluate import is_hit, load_eval_set
from ask_my_docs.hybrid import HybridStore
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import attach_catalog
from ask_my_docs.rerank import RerankStore, cross_encoder
from ask_my_docs.vectorstore import ChromaStore

MAX_K = 10
documents = attach_catalog(load_folder(config.DATA_DIR))
store = ChromaStore(name="data-day11")
store.sync(documents)
eval_sets = {
    "Week 1 (33)": load_eval_set(documents),
    "exact terms (16)": load_eval_set(documents, config.EVAL_DIR / "exact_terms.jsonl"),
}
cross_encoder()  # load the model before timing anything


def evaluate(retriever, items):
    """(ranks of the right chunk, median ms per question)."""
    ranks, times = [], []
    for item in items:
        start = time.perf_counter()
        hits = retriever.search(item["question"], MAX_K)
        times.append(time.perf_counter() - start)
        ranks.append(next((r for r, (c, _) in enumerate(hits, start=1) if is_hit(c, item)), None))
    return ranks, statistics.median(times) * 1000


def at(ranks, k):
    return sum(1 for r in ranks if r and r <= k) / len(ranks)


def mrr(ranks):
    return sum(1 / r for r in ranks if r) / len(ranks)


setups = {
    "vector": RerankStore(HybridStore(store, "vector"), enabled=False),
    "hybrid": RerankStore(HybridStore(store, "hybrid"), enabled=False),
    "vector + rerank": RerankStore(HybridStore(store, "vector")),
    "hybrid + rerank": RerankStore(HybridStore(store, "hybrid")),
}

print(f"\nFirst stage: top {config.RERANK_CANDIDATES} candidates. Reranker: {config.RERANK_MODEL}\n")
print(f"{'':<17}" + "".join(f"{name:>26}" for name in eval_sets) + f"{'ms/question':>14}")
print(f"{'':<17}" + f"{'hit@1 hit@3   MRR':>26}" * len(eval_sets))
all_ranks = {}
for name, retriever in setups.items():
    row, times = f"{name:<17}", []
    for set_name, items in eval_sets.items():
        ranks, ms = evaluate(retriever, items)
        all_ranks[name, set_name] = ranks
        times.append(ms)
        row += f"{'':>8}{at(ranks, 1):>5.0%} {at(ranks, 3):>5.0%} {mrr(ranks):>5.2f}"
    print(row + f"{statistics.mean(times):>14.0f}")

print("\nBoth sets together (49 questions)")
for name in setups:
    ranks = [r for s in eval_sets for r in all_ranks[name, s]]
    print(f"   {name:<17} hit@1 {at(ranks, 1):>4.0%}   hit@3 {at(ranks, 3):>4.0%}   MRR {mrr(ranks):.2f}")

print("\nQuestions the reranker moved (rank of the right chunk, hybrid -> hybrid + rerank)")
for set_name, items in eval_sets.items():
    for item, before, after in zip(items, all_ranks["hybrid", set_name], all_ranks["hybrid + rerank", set_name]):
        if before != after:
            show = lambda r: f"#{r}" if r else "-"  # noqa: E731
            print(f"   {show(before):>4} -> {show(after):<4} {item['question']}")
