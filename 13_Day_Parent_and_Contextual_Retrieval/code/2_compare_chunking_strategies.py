"""Small chunks, big chunks, parents and contextual prefixes, measured on all 61 questions.

Bigger chunks contain more text, so they "hit" more often almost by
definition. That's why this script also reports how much text reaches the LLM:
the context size of the top 3, in characters (about 4 per token).

Run:  python 2_compare_chunking_strategies.py
"""

import statistics
import time

from ask_my_docs import config
from ask_my_docs.evaluate import is_hit, load_eval_set
from ask_my_docs.hybrid import HybridStore
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import attach_catalog
from ask_my_docs.parents import ParentStore
from ask_my_docs.rerank import RerankStore, cross_encoder
from ask_my_docs.vectorstore import ChromaStore

K = 3
documents = attach_catalog(load_folder(config.DATA_DIR))
items = (load_eval_set(documents)
         + load_eval_set(documents, config.EVAL_DIR / "exact_terms.jsonl")
         + load_eval_set(documents, config.EVAL_DIR / "messy_questions.jsonl"))
cross_encoder()


def store_for(chunker):
    store = ChromaStore(chunker, name="data-day13")
    store.sync(documents, quiet=True)
    return store


def build(strategy, rerank):
    """One retriever per strategy, with or without the reranker in it."""
    if strategy.startswith("parents"):
        children = "children-200-contextual-of-sections" if "contextual" in strategy else "children-200-of-sections"
        inner = HybridStore(store_for(children))
        retriever = ParentStore(RerankStore(inner, enabled=rerank))
        retriever.sync(documents, quiet=True)
        return retriever
    return RerankStore(HybridStore(store_for(strategy)), enabled=rerank)


def measure(retriever):
    hit1 = hit3 = 0
    sizes, times = [], []
    for item in items:
        start = time.perf_counter()
        hits = retriever.search(item["question"], K)
        times.append(time.perf_counter() - start)
        hit1 += bool(hits) and is_hit(hits[0][0], item)
        hit3 += any(is_hit(c, item) for c, _ in hits)
        sizes.append(sum(len(c.text) for c, _ in hits))
    n = len(items)
    return hit1 / n, hit3 / n, statistics.mean(sizes), statistics.median(times) * 1000


strategies = {
    "recursive-500": "small chunks (Week 1 default)",
    "recursive-500-contextual": "same + '[document › section]' prefix",
    "sections": "one chunk per section (big)",
    "parents": "search 200-char children, return sections",
    "parents-contextual": "same, children get the prefix",
}
print(f"{len(items)} questions (Week 1 + exact terms + messy), k = {K}\n")
print(f"{'':<26} {'hybrid':>30}   {'hybrid + rerank':>30}")
print(f"{'strategy':<26} {'hit@1 hit@3 context    ms':>30}   {'hit@1 hit@3 context    ms':>30}")
for strategy, about in strategies.items():
    row = f"{strategy:<26}"
    for rerank in (False, True):
        h1, h3, size, ms = measure(build(strategy, rerank))
        row += f"    {h1:>5.0%} {h3:>5.0%} {size:>7,.0f} {ms:>5.0f}"
    print(row + f"   {about}")
print("\ncontext = characters sent to the LLM for the top 3 (average); ms = median retrieval time")
