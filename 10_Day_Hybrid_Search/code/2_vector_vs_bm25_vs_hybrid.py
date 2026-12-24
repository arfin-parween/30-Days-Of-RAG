"""Vector search, keyword search, or both? Measure it on two eval sets.

- ask_my_docs_eval.jsonl: the 33 questions from Week 1, mostly in everyday words
- exact_terms.jsonl:      16 questions that name a tool, a code or a term
                          ("What is Toggler?", "Where is Inkwell in Lisbon?")

Run:  python 2_vector_vs_bm25_vs_hybrid.py
"""

from ask_my_docs import config
from ask_my_docs.evaluate import hit_rate, load_eval_set, mrr, run_retrieval_eval
from ask_my_docs.hybrid import MODES, HybridStore
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import attach_catalog
from ask_my_docs.vectorstore import ChromaStore

documents = attach_catalog(load_folder(config.DATA_DIR))
store = ChromaStore(name="data-day10")
store.sync(documents)
eval_sets = {
    "Week 1 eval (33)": load_eval_set(documents),
    "exact terms (16)": load_eval_set(documents, config.EVAL_DIR / "exact_terms.jsonl"),
}
retrievers = {mode: HybridStore(store, mode) for mode in ("vector", "bm25", "hybrid")}
assert set(retrievers) == set(MODES)

ranks = {}
for set_name, items in eval_sets.items():
    print(f"\n{set_name}")
    print(f"   {'':<8} {'hit@1':>6} {'hit@3':>6} {'MRR':>6}")
    for mode, retriever in retrievers.items():
        results = run_retrieval_eval(items, retriever)
        ranks[set_name, mode] = [r.rank for r in results]
        print(f"   {mode:<8} {hit_rate(results, 1):>6.0%} {hit_rate(results, 3):>6.0%} {mrr(results):>6.2f}")


print(f"\nBoth sets together ({sum(len(i) for i in eval_sets.values())} questions)")
print(f"   {'':<8} {'hit@1':>6} {'hit@3':>6}")
for mode in retrievers:
    all_ranks = [r for s in eval_sets for r in ranks[s, mode]]
    at = lambda k: sum(1 for r in all_ranks if r and r <= k) / len(all_ranks)  # noqa: E731
    print(f"   {mode:<8} {at(1):>6.0%} {at(3):>6.0%}")


def show(rank):
    return f"#{rank}" if rank else "-"


for set_name, items in eval_sets.items():
    print(f"\n{set_name}: questions where vector and BM25 disagree (rank of the right chunk; - = not in top 10)")
    print(f"   {'vector':>6} {'bm25':>5} {'hybrid':>6}  question")
    for n, item in enumerate(items):
        v, b, h = (ranks[set_name, m][n] for m in ("vector", "bm25", "hybrid"))
        if v != b and (v != 1 or b != 1):
            print(f"   {show(v):>6} {show(b):>5} {show(h):>6}  {item['question']}")
