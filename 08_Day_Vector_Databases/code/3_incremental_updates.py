"""Update the index when documents change, without re-embedding everything.

Every chunk's id is a hash of its source and text. When a document changes,
only chunks with new text get new ids, so only they are embedded. Chunks whose
text disappeared are deleted.

This script works on a copy of data/ in .cache/, so your files are never touched.

Run:  python 3_incremental_updates.py
"""

import shutil

from ask_my_docs import config
from ask_my_docs.loaders import load_folder
from ask_my_docs.vectorstore import ChromaStore

docs = config.CACHE_DIR / "day08_docs"
shutil.rmtree(docs, ignore_errors=True)
shutil.copytree(config.DATA_DIR, docs, ignore=shutil.ignore_patterns("eval"))

store = ChromaStore(path=config.CACHE_DIR / "day08_chroma")
store.collection.delete(where={"position": {"$gte": 0}})  # start from an empty collection

print("1. First sync: everything is new")
store.sync(load_folder(docs))

print("\n2. Sync again, nothing changed")
store.sync(load_folder(docs))

print("\n3. Add a new section to the handbook")
handbook = docs / "zentrova_handbook.md"
handbook.write_text(
    handbook.read_text(encoding="utf-8")
    + "\n## Bikes\n\nEmployees can park bikes in the basement of the Lisbon office. "
    "Showers are on the first floor.\n",
    encoding="utf-8",
)
store.sync(load_folder(docs))
(chunk, score), *_ = store.search("Where can I leave my bike?", k=1)
print(f"   'Where can I leave my bike?' → {chunk.label()} ({score:.3f})")

print("\n4. Change one fact: the on-call bonus goes from 180 to 200 euros")
guide = docs / "zentrova_engineering_guide.md"
guide.write_text(guide.read_text(encoding="utf-8").replace("180 euros", "200 euros"), encoding="utf-8")
store.sync(load_folder(docs))
(chunk, score), *_ = store.search("How much extra do I get paid for being on call?", k=1)
print(f"   The top chunk now says: ...{chunk.text[chunk.text.find('bonus'):][:45]}...")

print("\n5. Delete the IT help page")
(docs / "zentrova_it_help.html").unlink()
store.sync(load_folder(docs))
print(f"   {store.count()} chunks in the database")
