"""Four kinds of questions your documents can't (fully) answer, and what retrieval hands the LLM for each.

For one question of each kind, this script runs the Ask My Docs v1.6 retriever
and asks the reranker which single sentence in the retrieved context looks most
like an answer. That sentence is the trap: a model that wants to be helpful
will use it.

Run:  python 1_kinds_of_dont_know.py           (one example per kind)
      python 1_kinds_of_dont_know.py --all     (all 29 unanswerable questions)

No LLM needed.
"""

import argparse
import re

from ask_my_docs import config
from ask_my_docs.evaluate import UNANSWERABLE_HARD, load_unanswerable
from ask_my_docs.hybrid import HybridStore
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import CURRENT_ONLY, attach_catalog
from ask_my_docs.parents import ParentStore
from ask_my_docs.rerank import RerankStore, rerank_scores
from ask_my_docs.vectorstore import ChromaStore

KINDS = {
    "off_topic": "OFF-TOPIC: the documents never discuss it",
    "near_miss": "NEAR MISS: the topic is there, this fact isn't",
    "false_premise": "FALSE PREMISE: the question assumes something untrue",
    "partial": "PARTLY ANSWERABLE: one half is there, the other isn't",
}
EXAMPLES = {
    "off_topic": "What salary does a senior engineer earn?",
    "near_miss": "What is the daily allowance for business trips inside my own country?",
    "false_premise": "Until what time can I deploy to production on Fridays?",
    "partial": "Which tool manages feature flags, and which team owns it?",
}

parser = argparse.ArgumentParser()
parser.add_argument("--all", action="store_true", help="show every unanswerable question")
args = parser.parse_args()

documents = attach_catalog(load_folder(config.DATA_DIR))
index = ParentStore(RerankStore(HybridStore(ChromaStore("children-200-contextual-of-sections", name="data"))))
index.sync(documents, quiet=True)

items = [{**i, "kind": "off_topic", "note": "Not in any document."} for i in load_unanswerable()]
items += load_unanswerable(UNANSWERABLE_HARD)
if not args.all:
    items = [i for i in items if i["question"] == EXAMPLES[i["kind"]]]

for kind, title in KINDS.items():
    group = [i for i in items if i["kind"] == kind]
    print(f"\n{title}\n" + "-" * len(title))
    for item in group:
        hits = index.search(item["question"], config.TOP_K, where=CURRENT_ONLY)
        best = index.explain[0][0]["rerank"]
        # Split the retrieved sections into sentences and let the reranker pick the most answer-like one.
        sentences = []
        for chunk, _ in hits:
            text = " ".join(line for line in chunk.text.splitlines() if not line.startswith("#"))  # PDF lines break mid-sentence
            sentences += [(chunk, s.strip()) for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) > 3]
        scores = rerank_scores(item["question"], [s for _, s in sentences])
        chunk, sentence = sentences[max(range(len(scores)), key=scores.__getitem__)]
        print(f'Q: {item["question"]}')
        print(f"   the documents: {item['note']}")
        print(f"   best chunk's reranker score: {best:.2f}")
        print(f'   most answer-like sentence:   "{sentence}"')
        print(f"                                ({chunk.label()})\n")
