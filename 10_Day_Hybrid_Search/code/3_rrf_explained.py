"""Reciprocal Rank Fusion, one question at a time, and what tuning it does.

Run:  python 3_rrf_explained.py
"""

from ask_my_docs import config
from ask_my_docs.evaluate import hit_rate, load_eval_set, mrr, run_retrieval_eval
from ask_my_docs.hybrid import RRF_K, HybridStore
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import attach_catalog
from ask_my_docs.vectorstore import ChromaStore

documents = attach_catalog(load_folder(config.DATA_DIR))
store = ChromaStore(name="data-day10")
store.sync(documents, quiet=True)
hybrid = HybridStore(store)


def rank(r):
    return f"#{r}" if r else "-"


print(f"1. How RRF scores each chunk: 1/({RRF_K} + vector rank) + 1/({RRF_K} + BM25 rank)")
for question in ("What is itdesk@zentrova.example for?", "Where should I keep API keys and passwords for my service?"):
    print(f"\n   Q: {question}")
    print(f"   {'vector':>6} {'bm25':>5} {'rrf':>7}  chunk")
    hits = hybrid.search(question, 4)
    for (chunk, _), info in zip(hits, hybrid.explain[0]):
        print(f"   {rank(info['vector_rank']):>6} {rank(info['bm25_rank']):>5} {info['rrf']:>7.4f}  {chunk.label()}")

print("\n2. Tuning: BM25 weight and candidates per retriever")
week1 = load_eval_set(documents)
exact = load_eval_set(documents, config.EVAL_DIR / "exact_terms.jsonl")
print(f"   {'':<28} {'Week 1 (33)':>18}   {'exact terms (16)':>18}")
print(f"   {'':<28} {'hit@1 hit@3  MRR':>18}   {'hit@1 hit@3  MRR':>18}")


def row(label, retriever):
    a, b = run_retrieval_eval(week1, retriever), run_retrieval_eval(exact, retriever)
    print(f"   {label:<28} {hit_rate(a, 1):>5.0%} {hit_rate(a, 3):>5.0%} {mrr(a):>5.2f}   "
          f"{hit_rate(b, 1):>5.0%} {hit_rate(b, 3):>5.0%} {mrr(b):>5.2f}")


row("vector only", HybridStore(store, "vector"))
for candidates in (10, 20):
    for weight in (1.0, 0.5, 0.3):
        row(f"hybrid, {candidates} each, bm25 x{weight}", HybridStore(store, "hybrid", candidates, weight))
row("bm25 only", HybridStore(store, "bm25"))
