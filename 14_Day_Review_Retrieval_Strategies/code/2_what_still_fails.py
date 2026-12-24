"""The questions the best Week 2 setup still gets wrong, and what it retrieved instead.

The scorecard tells you how often. This tells you why, which is where the next
improvement comes from.

Run:  python 2_what_still_fails.py
"""

from ask_my_docs import config
from ask_my_docs.evaluate import is_hit, load_eval_set
from ask_my_docs.hybrid import HybridStore
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import attach_catalog
from ask_my_docs.parents import ParentStore
from ask_my_docs.rerank import RerankStore
from ask_my_docs.vectorstore import ChromaStore

documents = attach_catalog(load_folder(config.DATA_DIR))
items = (load_eval_set(documents)
         + load_eval_set(documents, config.EVAL_DIR / "exact_terms.jsonl")
         + load_eval_set(documents, config.EVAL_DIR / "messy_questions.jsonl"))
store = ChromaStore("children-200-contextual-of-sections", name="data-day14")
best = ParentStore(RerankStore(HybridStore(store)))
best.sync(documents, quiet=True)

print("Setup: parents & contextual children + hybrid + reranker (v1.6 default), questions as typed\n")
for item in items:
    hits = best.search(item["question"], 3)
    if hits and is_hit(hits[0][0], item):
        continue
    print(f"Q: {item['question']}")
    print(f"   answer is in: {item['source']}  (\"{item['evidence']}\")")
    for rank, ((chunk, _), info) in enumerate(zip(hits, best.explain[0]), start=1):
        child = " ".join(info["child"].split("\n", 1)[-1].split())  # without the prefix, on one line
        mark = "  <- has the answer" if is_hit(chunk, item) else ""
        print(f"   #{rank} {chunk.label():<48} via \"{child[:50]}…\"{mark}")
    print()
