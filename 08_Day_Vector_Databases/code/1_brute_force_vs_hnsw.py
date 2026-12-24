"""Brute force vs HNSW: why vector databases use approximate search.

Week 1 compared the question with EVERY chunk (matrix @ q). That's exact, and
fine for 34 chunks. Here we try 1,000 to 100,000 vectors and compare it with
Chroma's HNSW index, measuring speed and recall (how many of the true top 10
the index finds).

The vectors are synthetic: 384 numbers like our embeddings, grouped into
clusters like real documents are. Embedding 100,000 real chunks on a laptop
CPU would take a long time.

Run:  python 1_brute_force_vs_hnsw.py
"""

import time

import chromadb
import numpy as np

from ask_my_docs import config

DIM, QUERIES, K = 384, 200, 10
rng = np.random.default_rng(42)


# Real embeddings use 384 numbers, but they vary along far fewer directions
# (texts are about a limited set of things). We copy that: points live in a
# 16-dimensional space of topics, projected into 384 dimensions.
PROJECTION = rng.normal(size=(16, DIM))


def make_vectors(n: int) -> np.ndarray:
    topics = rng.normal(size=(max(n // 50, 20), 16))
    points = topics[rng.integers(len(topics), size=n)] + 0.5 * rng.normal(size=(n, 16))
    vectors = points @ PROJECTION + 0.5 * rng.normal(size=(n, DIM))
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype("float32")


def benchmark(n: int, client) -> dict:
    """Time exact and HNSW search over n vectors; return the measurements."""
    data = make_vectors(n)
    picks = rng.integers(n, size=QUERIES)
    queries = data[picks] + 0.05 * rng.normal(size=(QUERIES, DIM)).astype("float32")
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    # Exact search, one question at a time, like a real app. We report the
    # median time per question, so a few slow outliers don't distort it.
    exact, times = [], []
    for q in queries:
        t0 = time.perf_counter()
        exact.append(np.argsort(data @ q)[::-1][:K])
        times.append(time.perf_counter() - t0)
    brute_ms = float(np.median(times)) * 1000

    # HNSW in Chroma.
    if "bench" in [c.name for c in client.list_collections()]:  # left over from a stopped run
        client.delete_collection("bench")
    col = client.create_collection("bench", configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)
    t0 = time.perf_counter()
    for i in range(0, n, 5000):
        col.add(ids=[str(j) for j in range(i, min(i + 5000, n))], embeddings=data[i : i + 5000])
    build_s = time.perf_counter() - t0

    for q in queries[:20]:  # warm up: the first queries load the index into memory
        col.query(query_embeddings=[q], n_results=K, include=[])
    found, times = [], []
    for q in queries:
        t0 = time.perf_counter()
        found.append(col.query(query_embeddings=[q], n_results=K, include=[])["ids"][0])
        times.append(time.perf_counter() - t0)
    hnsw_ms = float(np.median(times)) * 1000
    recall = np.mean([len(set(map(int, f)) & set(e)) / K for f, e in zip(found, exact)])
    client.delete_collection("bench")
    return {"n": n, "mb": data.nbytes / 1e6, "brute_ms": brute_ms, "hnsw_ms": hnsw_ms,
            "recall": recall, "build_s": build_s}


if __name__ == "__main__":
    print(f"{'vectors':>9} {'memory':>8} {'brute force':>12} {'HNSW':>9} {'HNSW recall@10':>15} {'build HNSW':>11}")
    print("-" * 70)
    client = chromadb.PersistentClient(path=str(config.CACHE_DIR / "day08_benchmark"))
    for n in (1_000, 10_000, 100_000):
        r = benchmark(n, client)
        print(f"{n:>9,} {r['mb']:>6.1f}MB {r['brute_ms']:>10.2f}ms {r['hnsw_ms']:>7.2f}ms "
              f"{r['recall']:>14.1%} {r['build_s']:>10.1f}s")
    print(
        "\nBrute force gets slower in step with the number of vectors. HNSW barely does,"
        "\nbut it is approximate: on harder data it can miss some of the true nearest neighbours."
    )
