"""Filter before the search, or after it? It matters more than it looks.

post-filter: take the top k of ALL chunks, then throw away the ones that don't match
pre-filter:  search only among the chunks that match (Chroma's `where`)

We simulate a user who picked the right department for every eval question,
so every filter is correct. Then we count what each method gives back.

Run:  python 4_pre_vs_post_filtering.py
"""

from ask_my_docs import config
from ask_my_docs.evaluate import is_hit, load_eval_set
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import attach_catalog, load_catalog
from ask_my_docs.vectorstore import ChromaStore

K = 3
documents = attach_catalog(load_folder(config.DATA_DIR))
store = ChromaStore(name="data-day09")
store.sync(documents, quiet=True)
items = load_eval_set(documents)
department = {source: entry["department"] for source, entry in load_catalog().items()}


def matches(chunk, where_department):
    return chunk.meta.get("department") == where_department


def post_filter(question, dept, fetch):
    hits = store.search(question, fetch)
    return [(c, s) for c, s in hits if matches(c, dept)][:K]


def pre_filter(question, dept):
    return store.search(question, K, where={"department": dept})


methods = {
    f"post-filter (top {K}, then filter)": lambda q, d: post_filter(q, d, K),
    f"post-filter (top {K * 4}, then filter)": lambda q, d: post_filter(q, d, K * 4),
    "pre-filter (Chroma where)": pre_filter,
}

print(f"{len(items)} questions, each filtered to its own department. k = {K}.\n")
print(f"{'method':<34} {'avg results':>11} {'fewer than k':>13} {'none':>6} {'hit@3':>6}")
print("-" * 74)
for name, method in methods.items():
    counts, hits = [], 0
    for item in items:
        results = method(item["question"], department[item["source"]])
        counts.append(len(results))
        hits += any(is_hit(c, item) for c, _ in results)
    short = sum(c < K for c in counts)
    empty = sum(c == 0 for c in counts)
    print(f"{name:<34} {sum(counts) / len(counts):>11.1f} {short:>13} {empty:>6} {hits / len(items):>6.0%}")

question = "How often do I have to change my password?"
item = next(i for i in items if i["question"] == question)
dept = department[item["source"]]
print(f"\nExample: {question!r}  (filter: department={dept})")
for name, method in methods.items():
    results = method(question, dept)
    print(f"\n  {name}: {len(results)} result(s)")
    for chunk, score in results:
        print(f"     {score:.3f}  {chunk.label()}{'   <- has the answer' if is_hit(chunk, item) else ''}")
