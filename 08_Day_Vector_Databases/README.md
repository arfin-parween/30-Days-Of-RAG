<div align="center">

# 30 Days of RAG: Day 8 · Vector Databases

[← Day 7](../07_Day_Review_Ask_My_Docs_v1/README.md) · [🏠 Home](../README.md) · [Day 9 →](../09_Day_Metadata_and_Filtering/README.md)

</div>

---

## 📔 Day 8

- [What you'll learn today](#what-youll-learn-today)
- [What's wrong with a .npy file?](#whats-wrong-with-a-npy-file)
- [How vector databases search fast: HNSW](#how-vector-databases-search-fast-hnsw)
- [Chroma in five steps](#chroma-in-five-steps)
- [Incremental updates](#incremental-updates)
- [Ask My Docs v1.1](#ask-my-docs-v11)
- [Choosing a vector database](#choosing-a-vector-database)
- [Hands-on](#hands-on)
- [Exercises](#-exercises-day-8)
- [Recap](#recap)

## What you'll learn today

Week 2 is about better retrieval, and it starts with where the vectors live. Today you'll:

1. See what a vector database adds to the `.npy` file from Week 1
2. Measure **brute-force search against HNSW**, the index most vector databases use, from 1,000 to 100,000 vectors
3. Use **Chroma** to store, search, filter and delete chunks
4. Make indexing **incremental**: when a document changes, only the changed chunks are embedded again
5. Move Ask My Docs to Chroma (**v1.1**) and prove with the scorecard that nothing got worse

⏱️ Time: about 1.5 hours. New package: `chromadb` (run `pip install -r requirements.txt`).

## What's wrong with a .npy file?

Nothing, for 34 chunks. Week 1's index was a matrix in a file, and search was one line: `matrix @ q`. It breaks down as your documents grow:

| Problem | `.npy` file | Vector database |
|---------|-------------|-----------------|
| **Search speed** | Compares the question with every chunk | An index (HNSW) checks only a small part |
| **Updates** | Change one word and everything is re-embedded | Add, update and delete single chunks |
| **Metadata** | Kept separately, in Python | Stored with each vector, and you can filter on it |
| **Memory** | The whole matrix in RAM | Kept on disk, loaded as needed |
| **Sharing** | One process, one machine | Can run as a server for many apps |

A vector database is a database whose main query is "find the vectors closest to this one", usually with metadata filters on top.

## How vector databases search fast: HNSW

Brute force compares the question with every vector. **HNSW** (Hierarchical Navigable Small World) avoids that by building a graph in layers:

<p align="center">
  <img src="images/hnsw.svg" alt="Three layers of a graph. The search starts at one node in the sparse top layer, hops towards the question, drops down a layer, hops again, and ends at the nearest node in the bottom layer, which holds every vector." width="100%">
</p>

It's like finding a street in a new city: take the motorway to the right district, then main roads, then side streets. Each hop moves to whichever neighbour is closest to the question, so only a few dozen vectors are compared, not all of them.

The catch is that HNSW is **approximate**: a greedy search can stop next to the best match without reaching it. Let's measure both speed and accuracy:

```bash
python 08_Day_Vector_Databases/code/1_brute_force_vs_hnsw.py
```

```
  vectors   memory  brute force      HNSW  HNSW recall@10  build HNSW
----------------------------------------------------------------------
    1,000    1.5MB       0.10ms    1.60ms         100.0%        0.3s
   10,000   15.4MB       0.73ms    1.43ms         100.0%        2.3s
  100,000  153.6MB       7.16ms    2.11ms         100.0%       83.5s
```

<p align="center">
  <img src="images/brute_force_vs_hnsw.png" alt="Line chart: brute-force query time grows from about 0.1 ms at 1,000 vectors to several milliseconds at 100,000, while HNSW stays between about 1 and 2 ms" width="780">
</p>

(Times are the median per question. The chart comes from a separate run with more sizes. Timings on a laptop vary by a few milliseconds between runs; the shape doesn't.)

What this shows:

- **Brute force grows with the data**: about 70 times slower from 1,000 to 100,000 vectors. At a million it would be around 70 ms per question.
- **HNSW barely notices**: 1.6 ms to 2.1 ms. At small sizes it's actually *slower*, because each call to Chroma has about 1 ms of fixed overhead. For a few thousand chunks, `matrix @ q` is perfectly fine.
- **Building the index costs time**: about 80 seconds for 100,000 vectors. You pay once at indexing time to make every question fast.
- **Recall depends on your data.** These vectors are synthetic but shaped like real embeddings, and HNSW found 100% of the true top 10. On an earlier test run with purely random vectors (which real embeddings never look like), recall at 100,000 dropped to 53%. If you ever see search results that are oddly worse than brute force, raising `ef_search` (how many candidates HNSW keeps while searching) trades speed for recall.

## Chroma in five steps

[Chroma](https://www.trychroma.com/) is an open-source vector database that runs inside your Python process, like SQLite, so there's no server to install. [`2_chroma_tour.py`](code/2_chroma_tour.py) shows everything Ask My Docs needs:

```python
client = chromadb.PersistentClient(path=".cache/day08_tour")       # 1. a database in a folder
collection = client.create_collection(                             # 2. a "table" of vectors
    "tour", configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)
collection.add(ids=..., embeddings=..., documents=..., metadatas=...)
collection.query(query_embeddings=q, n_results=3)                  # 3. search
collection.query(query_embeddings=q, n_results=2,                  # 4. search with a filter
                 where={"source": "zentrova_handbook.md"})
collection.delete(where={"source": "zentrova_it_help.html"})       # 5. delete
```

Two details matter:

- **`embedding_function=None`.** Chroma can embed text for you with its own default model. We switch that off and always pass our own vectors, so the embedding model is chosen in one place (`config.py`) and is the same for chunks and questions. Mixing models would silently break search.
- **Chroma returns distance, not similarity.** With cosine space, distance = 1 − similarity, so `ChromaStore` converts it back. A vector database that returns "0.23" might mean either; always check which.

The filter is a preview of tomorrow:

```
3. Search with a filter: How long must my password be?
   where=None
     0.756  zentrova_it_help.html › Introduction
     0.697  zentrova_handbook.md › Security
   where={'source': 'zentrova_handbook.md'}
     0.697  zentrova_handbook.md › Security
     0.610  zentrova_handbook.md › Equipment
```

## Incremental updates

With the `.npy` file, any change to any document re-embedded **everything**. In [`vectorstore.py`](code/ask_my_docs/vectorstore.py), every chunk's id is a hash of its source and its text:

```python
def chunk_id(chunk):
    return hashlib.sha256(f"{chunk.source}\n{chunk.text}".encode()).hexdigest()[:24]
```

Same text, same id. So `sync()` can compare the chunks it wants with the ids already in the database, embed only the new ones, and delete the ones that disappeared. [`3_incremental_updates.py`](code/3_incremental_updates.py) tries it on a copy of `data/`:

```
1. First sync: everything is new
Synced 34 chunks: 34 added, 0 removed, 0 unchanged (3.6s)

2. Sync again, nothing changed
Synced 34 chunks: 0 added, 0 removed, 34 unchanged (0.0s)

3. Add a new section to the handbook
Synced 35 chunks: 1 added, 0 removed, 34 unchanged (0.0s)
   'Where can I leave my bike?' → zentrova_handbook.md › Bikes (0.628)

4. Change one fact: the on-call bonus goes from 180 to 200 euros
Synced 35 chunks: 1 added, 1 removed, 34 unchanged (0.1s)
   The top chunk now says: ...bonus of 200 euros for every week they are on...

5. Delete the IT help page
Synced 31 chunks: 0 added, 4 removed, 31 unchanged (0.0s)
```

Changing one fact re-embeds one chunk, not 35. With thousands of documents that's the difference between seconds and hours. Step 4 also shows the other half of the job: **the old chunk is deleted**. If it weren't, the old 180 euros and the new 200 euros would both be in the database, and Ask My Docs could quote either.

> 💡 One caveat: fixed-size and recursive chunkers can shift every boundary after an edit near the top of a long document, so more chunks change than you'd expect. Section-based chunkers keep edits local. That's one more trade-off to weigh when you pick a chunker.

Each document set gets its own collection, named after the folder, chunker and embedding model, so running Ask My Docs on your own folder never touches the course data, and vectors from two different models never end up in one collection.

## Ask My Docs v1.1

[`4_ask_my_docs.py`](code/4_ask_my_docs.py) now uses Chroma by default. On startup it syncs instead of rebuilding:

```
📚 Ask My Docs v1.1 · data · recursive-500 · k=3 · llama3.2
Loaded 4 documents
Synced 34 chunks: 0 added, 0 removed, 34 unchanged (0.1s)
Type a question, or :quit to exit.
```

Did moving to a database change the results? That's what the scorecard is for:

```bash
python 08_Day_Vector_Databases/code/5_scorecard.py --retrieval-only --store chroma
python 08_Day_Vector_Databases/code/5_scorecard.py --retrieval-only --store numpy
```

```
│ chroma · recursive-500 · k=3 · min_score=0.0 · BAAI/bge-small-en-v1.5
│ Retrieval (33 questions)
│   hit@1    79%    hit@3    97%    MRR 0.88

│ numpy · recursive-500 · k=3 · min_score=0.0 · BAAI/bge-small-en-v1.5
│ Retrieval (33 questions)
│   hit@1    79%    hit@3    97%    MRR 0.88
```

Identical, as it should be: with 34 chunks HNSW finds the exact nearest neighbours. This is a **refactor**: the infrastructure changed and quality didn't. Checking that it really didn't is a habit that saves you from a lot of "it worked yesterday" bugs.

## Choosing a vector database

| Database | Runs as | Good to know |
|----------|---------|--------------|
| [Chroma](https://github.com/chroma-core/chroma) | In your process or a server | What we use. Easy to start with; metadata filters built in |
| [Qdrant](https://github.com/qdrant/qdrant) | Server (Docker), or local mode in Python | Fast filtering, written in Rust |
| [LanceDB](https://github.com/lancedb/lancedb) | In your process | Stores data in files on disk or in cloud storage |
| [pgvector](https://github.com/pgvector/pgvector) | An extension for PostgreSQL | Keeps vectors next to your other data, with SQL |
| [FAISS](https://github.com/facebookresearch/faiss) | A library, not a database | Very fast search; you handle storage and metadata yourself |
| [Milvus](https://github.com/milvus-io/milvus), [Weaviate](https://github.com/weaviate/weaviate) | Servers | Built for large, distributed deployments |
| Elasticsearch, OpenSearch | Search servers | Keyword search and vector search in one system (see Day 10) |
| Managed services (Pinecone and others) | Hosted for you | No servers to run; you pay per use |

For learning and for most small projects, pick the one that's easiest to run. A few hundred thousand chunks fit comfortably in any of them. Choose by how you want to **operate** it (embedded, Postgres, a managed service) far more than by benchmarks. Because Ask My Docs only uses `sync`, `search` and `search_many`, switching later means rewriting one file.

## Hands-on

Install the new package first: `pip install -r requirements.txt`. Then, from the repo root:

1. **Benchmark:** `python 08_Day_Vector_Databases/code/1_brute_force_vs_hnsw.py` (takes 1 to 2 minutes, mostly building the 100,000-vector index)
2. **Tour:** `python 08_Day_Vector_Databases/code/2_chroma_tour.py`
3. **Updates:** `python 08_Day_Vector_Databases/code/3_incremental_updates.py`
4. **Chat:** `python 08_Day_Vector_Databases/code/4_ask_my_docs.py`, then quit, edit a file in `data/`, start it again, and watch `sync` pick up only your change. (Undo your edit afterwards with `git checkout data/`.)
5. **Scorecard:** `python 08_Day_Vector_Databases/code/5_scorecard.py --retrieval-only`

The database lives in `.cache/chroma/`. Deleting that folder is always safe; the next run rebuilds it.

## 💻 Exercises: Day 8

### Level 1

1. Run the benchmark. At what number of vectors does HNSW become faster than brute force on your machine?
2. In `2_chroma_tour.py`, search with `where={"source": "zentrova_travel_policy.pdf"}` for a question about passwords. What comes back, and what does that tell you about filters?
3. Explain in two sentences why `chunk_id` uses the text of the chunk rather than its position.

### Level 2

1. **ef_search.** Add `"ef_search": 10` to the benchmark's `configuration` and run it again. What happens to recall and speed? Try 10, 50 and 400.
2. **Another database.** Write a `QdrantStore` with the same `sync`, `search` and `search_many` methods, using Qdrant's local mode (`QdrantClient(path=...)`). Run the scorecard with it. Do you get the same numbers?
3. **Memory.** How much memory would 1 million chunks need with our 384-dimension model? With OpenAI's `text-embedding-3-large` (3,072 dimensions)?

### Level 3

1. **Real embeddings at scale.** Download a large text collection (for example the Wikipedia articles in a category), chunk and embed 20,000 chunks, and repeat the benchmark with real embeddings instead of synthetic ones. Is recall the same?
2. **Stale chunks.** Make a sync that only adds chunks (no deletes), change a fact, and show with a question that Ask My Docs can now retrieve both the old and the new value. Then explain the bug in your own words.
3. **Quantization.** Store vectors as `int8` instead of `float32` (4 times less memory) in the numpy index, and measure how much the scorecard changes.

Share your solutions in [`community-solutions/day-08/<your-username>/`](../community-solutions/README.md).

## Recap

- A **vector database** stores vectors with their text and metadata, searches them fast, and lets you update single chunks.
- **HNSW** searches a layered graph instead of every vector. It stays fast as data grows, but it's approximate, and its recall depends on your data and on `ef_search`.
- For small collections, brute force is fine and sometimes faster.
- **Content-hash ids** make updates incremental: embed what's new, **delete what's gone**.
- Never mix embedding models in one collection, and always check whether a database returns distance or similarity.
- After changing infrastructure, run the scorecard: the same numbers mean you didn't break anything.

🎉 **Nice!** Ask My Docs now runs on a real vector database. Tomorrow you'll use the metadata stored with every chunk to filter searches, and see when that helps and when it hurts.

---

<div align="center">

[← Day 7](../07_Day_Review_Ask_My_Docs_v1/README.md) · [🏠 Home](../README.md) · [Day 9 →](../09_Day_Metadata_and_Filtering/README.md)

⭐ If this helped, star the repo so others can find it.

</div>
