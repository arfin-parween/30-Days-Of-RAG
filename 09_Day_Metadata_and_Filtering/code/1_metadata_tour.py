"""What metadata each chunk carries, and how to filter on it.

Run:  python 1_metadata_tour.py
"""

from ask_my_docs import config
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import attach_catalog, parse_filter
from ask_my_docs.vectorstore import ChromaStore

documents = attach_catalog(load_folder(config.DATA_DIR))

print("1. Document metadata (from the loader + data/metadata/catalog.json)\n")
print(f"   {'source':<32} {'type':<5} {'department':<12} {'status':<9} updated")
for doc in documents:
    m = doc.metadata
    print(f"   {m['source']:<32} {m['type']:<5} {m.get('department', '-'):<12} {m['status']:<9} {m.get('updated', '-')}")

store = ChromaStore(name="data-day09")
store.sync(documents, quiet=True)
(chunk, _), *_ = store.search("How much is the on-call bonus?", k=1)
print("\n2. Every chunk carries its document's metadata:")
print(f"   {chunk.label()}")
print(f"   {chunk.meta}")

question = "What do I need to do before I can start working here?"
print(f"\n3. Q: {question}")
for text in ("", "department=engineering", "department!=engineering", "updated>=20261001"):
    where = parse_filter(text)
    hits = store.search(question, k=3, where=where)
    print(f"\n   filter: {text or '(none)'}")
    print(f"   where:  {where}")
    for chunk, score in hits:
        print(f"     {score:.3f}  {chunk.label()}  [{chunk.meta['department']}, {chunk.meta['updated']}]")
