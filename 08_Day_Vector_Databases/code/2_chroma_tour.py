"""A tour of Chroma: store chunks, search them, filter them, update them.

Run:  python 2_chroma_tour.py
"""

import chromadb

from ask_my_docs import config
from ask_my_docs.chunkers import chunk_all
from ask_my_docs.embeddings import embed, normalize
from ask_my_docs.loaders import load_folder

# 1. A client stores everything in a folder. Delete the folder and it's gone.
client = chromadb.PersistentClient(path=str(config.CACHE_DIR / "day08_tour"))
if "tour" in [c.name for c in client.list_collections()]:
    client.delete_collection("tour")

# 2. A collection is like a table: ids, vectors, texts and metadata.
#    We pass embedding_function=None because we always bring our own vectors.
collection = client.create_collection("tour", configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)

chunks = chunk_all(load_folder(config.DATA_DIR), "recursive-500")
collection.add(
    ids=[f"chunk-{i}" for i in range(len(chunks))],
    embeddings=normalize(embed([c.text for c in chunks])).tolist(),
    documents=[c.text for c in chunks],
    metadatas=[{"source": c.source, "title": c.title} for c in chunks],
)
print(f"1. Added {collection.count()} chunks\n")

# 3. Search: Chroma returns cosine DISTANCE (0 = identical), so similarity = 1 - distance.
question = "What is the hotel limit in Paris?"
q = normalize(embed([question])).tolist()
result = collection.query(query_embeddings=q, n_results=3)
print(f"2. Search: {question}")
for meta, dist in zip(result["metadatas"][0], result["distances"][0]):
    print(f"   {1 - dist:.3f}  {meta['source']} › {meta['title']}")

# 4. Filter on metadata: only search one document.
question = "How long must my password be?"
q = normalize(embed([question])).tolist()
print(f"\n3. Search with a filter: {question}")
for where in (None, {"source": "zentrova_handbook.md"}):
    result = collection.query(query_embeddings=q, n_results=2, where=where)
    print(f"   where={where}")
    for meta, dist in zip(result["metadatas"][0], result["distances"][0]):
        print(f"     {1 - dist:.3f}  {meta['source']} › {meta['title']}")

# 5. Get and delete by id or by metadata, like rows in a database.
pdf = collection.get(where={"source": "zentrova_travel_policy.pdf"})
print(f"\n4. get(where=source 'zentrova_travel_policy.pdf'): {len(pdf['ids'])} chunks, ids {pdf['ids'][:3]} ...")
collection.delete(where={"source": "zentrova_it_help.html"})
print(f"5. delete(where=source 'zentrova_it_help.html'): {collection.count()} chunks left")

client.delete_collection("tour")
