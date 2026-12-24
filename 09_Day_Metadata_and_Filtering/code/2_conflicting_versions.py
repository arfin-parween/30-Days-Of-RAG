"""Old versions of a document poison retrieval. A metadata filter fixes it.

We add the 2024 travel policy (data/archive/) to the index. It's similar to the
current one, but most of its facts are out of date. Then we ask the travel
questions with and without the filter status != archived.

Run:  python 2_conflicting_versions.py
"""

from ask_my_docs import config
from ask_my_docs.evaluate import hit_rate, load_eval_set, mrr, run_retrieval_eval
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import CURRENT_ONLY, attach_catalog
from ask_my_docs.vectorstore import ChromaStore

K = 3
EXAMPLES = ("How much can I spend on a hotel in London?", "What number do I call if something goes wrong abroad?")
documents = attach_catalog(load_folder(config.DATA_DIR) + load_folder(config.ARCHIVE_DIR))
store = ChromaStore(name="data-with-archive-day09")
store.sync(documents)

items = load_eval_set(documents)
travel = [i for i in items if i["source"] == "zentrova_travel_policy.pdf"]


def show(question: str, where: dict | None) -> int:
    """Print the top K and return how many chunks came from archived documents."""
    archived = 0
    for chunk, score in store.search(question, K, where=where):
        old = chunk.meta.get("status") == "archived"
        archived += old
        print(f"     {score:.3f}  {chunk.label():<55} {'ARCHIVED' if old else ''}")
    return archived


print(f"\n1. Without a filter, old and new answers compete (top {K})")
for question in EXAMPLES:
    print(f"\n   Q: {question}")
    show(question, None)

print(f"\n   Same questions with where={CURRENT_ONLY}:")
for question in EXAMPLES:
    print(f"\n   Q: {question}")
    show(question, CURRENT_ONLY)

print(f"\n2. All {len(travel)} travel questions: how often is an archived chunk in the top {K}?")
for label, where in (("no filter", None), ("status != archived", CURRENT_ONLY)):
    hits = store.search_many([i["question"] for i in travel], K, where=where)
    polluted = sum(any(c.meta.get("status") == "archived" for c, _ in h) for h in hits)
    first = sum(h[0][0].meta.get("status") == "archived" for h in hits)
    print(f"   {label:<20} archived chunk in top {K}: {polluted}/{len(travel)}   ranked #1: {first}/{len(travel)}")

print(f"\n3. The whole eval set ({len(items)} questions), archive in the index")
print(f"   {'':<20} {'hit@1':>6} {'hit@3':>6} {'MRR':>6}")
for label, where in (("no filter", None), ("status != archived", CURRENT_ONLY)):
    results = run_retrieval_eval(items, store, where=where)
    print(f"   {label:<20} {hit_rate(results, 1):>6.0%} {hit_rate(results, 3):>6.0%} {mrr(results):>6.2f}")
