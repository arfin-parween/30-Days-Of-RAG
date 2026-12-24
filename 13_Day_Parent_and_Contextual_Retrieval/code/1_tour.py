"""Parent-document retrieval and contextual chunks, on one question each.

Run:  python 1_tour.py           (cheap contextual prefixes, no LLM needed)
      python 1_tour.py --llm     (also let your LLM write the context for three chunks)
"""

import sys

from ask_my_docs import config
from ask_my_docs.chunkers import CHUNKERS, chunk_all
from ask_my_docs.hybrid import HybridStore
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import attach_catalog
from ask_my_docs.parents import ParentStore
from ask_my_docs.rerank import RerankStore
from ask_my_docs.vectorstore import ChromaStore

documents = attach_catalog(load_folder(config.DATA_DIR))


def store_for(chunker):
    store = ChromaStore(chunker, name="data-day13")
    store.sync(documents, quiet=True)
    return store


question = "Can I deploy over the Christmas holidays?"
print("1. Parent-document retrieval")
print(f"   Q: {question}\n")
print("   Small chunks (recursive-500), top 3:")
for chunk, score in HybridStore(store_for("recursive-500")).search(question, 3):
    print(f"     {score:.3f}  {chunk.label()}")

parents = ParentStore(RerankStore(HybridStore(store_for("children-200-contextual-of-sections")), enabled=False))
parents.sync(documents, quiet=True)
print("\n   Children (200 chars, with the contextual prefix) searched, parents returned, top 3:")
for (parent, score), info in zip(parents.search(question, 3), parents.explain[0]):
    child = info["child"].split("\n", 1)[-1]  # without the prefix line
    print(f"     {score:.3f}  {parent.label():<45} {len(parent.text):>5} chars   "
          f"(child #{info['child_rank']}: \"{child[:55]}…\")")

print("\n2. Contextual chunks: the same chunk, before and after")
plain = {c.text[:60]: c for c in chunk_all(documents, "recursive-500")}
for chunk in chunk_all(documents, "recursive-500-contextual"):
    if "Being on call is paid" in chunk.text or "Every year there is a production freeze" in chunk.text:
        body = chunk.text.split("\n", 1)[1]
        print(f"\n   before: {body[:90]}…")
        print(f"   after:  {chunk.text.splitlines()[0]}")
        print(f"           {body[:90]}…")

if "--llm" in sys.argv:
    from ask_my_docs.contextual import chunk_context

    print(f"\n3. Contexts written by {config.LLM_MODEL} (one LLM call per chunk, cached in .cache/contextual/)")
    guide = next(d for d in documents if d.metadata["source"] == "zentrova_engineering_guide.md")
    for chunk in CHUNKERS["recursive-500"](guide)[2:5]:
        print(f"\n   chunk:   {chunk.text[:80]}…")
        print(f"   context: {chunk_context(guide, chunk)}")
