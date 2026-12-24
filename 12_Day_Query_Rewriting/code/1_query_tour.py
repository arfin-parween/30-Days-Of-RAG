"""See what rewrite, multi-query and HyDE turn a messy question into.

Run:  python 1_query_tour.py            (your LLM writes the queries)
      python 1_query_tour.py --hand     (the hand-written ones from data/eval/messy_questions.jsonl)
"""

import sys

from ask_my_docs import config
from ask_my_docs.evaluate import is_hit, load_eval_set
from ask_my_docs.hybrid import HybridStore
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import attach_catalog
from ask_my_docs.query import STRATEGIES, QueryStore, llm_queries
from ask_my_docs.vectorstore import ChromaStore

QUESTIONS = ["baby on the way, how much time off do I get", "the app where you put receipts in"]

documents = attach_catalog(load_folder(config.DATA_DIR))
store = ChromaStore(name="data-day12")
store.sync(documents, quiet=True)
items = {i["question"]: i for i in load_eval_set(documents, config.EVAL_DIR / "messy_questions.jsonl")}


def hand_written(question: str, strategy: str) -> list[str]:
    item = items[question]
    return {"rewrite": [item["rewrite"]], "multi": [question] + item["variants"], "hyde": [item["hyde"]]}[strategy]


generate = hand_written if "--hand" in sys.argv else llm_queries
print(f"Queries written by: {'hand (data/eval/messy_questions.jsonl)' if generate is hand_written else config.LLM_MODEL}")

for question in QUESTIONS:
    item = items[question]
    print(f"\nQ: {question}")
    for strategy in STRATEGIES:
        retriever = QueryStore(HybridStore(store, "hybrid"), strategy, generate)
        hits = retriever.search(question, 10)
        rank = next((r for r, (c, _) in enumerate(hits, start=1) if is_hit(c, item)), None)
        print(f"\n   {strategy:<8} right chunk at {'#' + str(rank) if rank else 'not in top 10'}")
        for query in retriever.last_queries[0]:
            print(f"            → {query[:110]}{'…' if len(query) > 110 else ''}")
