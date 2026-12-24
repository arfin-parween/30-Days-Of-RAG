"""Score every chunker on the eval set and print a scorecard.

Run:  python 3_evaluate_chunkers.py            (all chunkers)
      python 3_evaluate_chunkers.py --misses   (also list the questions each one got wrong)
"""

import argparse

import tiktoken

from chunkers import CHUNKERS, chunk_all
from embeddings import EMBED_MODEL, REPO_ROOT
from evaluate import hit_rate, load_eval_set, mrr, run_eval
from index import build_index
from loaders import load_folder

parser = argparse.ArgumentParser()
parser.add_argument("--misses", action="store_true", help="list the questions missed at k=3")
args = parser.parse_args()

encoder = tiktoken.get_encoding("o200k_base")
documents = load_folder(REPO_ROOT / "data")
items = load_eval_set(documents)
print(f"{len(items)} questions · {len(documents)} documents · embeddings: {EMBED_MODEL}\n")

header = (
    f"{'chunker':<22} {'chunks':>6} {'avg tok':>8} {'max tok':>8}"
    f" {'hit@1':>6} {'hit@3':>6} {'hit@5':>6} {'MRR':>6}"
)
print(header)
print("-" * len(header))

misses = {}
for name in CHUNKERS:
    chunks = chunk_all(documents, name)
    matrix = build_index(chunks, name=f"day06-{name}", quiet=True)
    results = run_eval(items, chunks, matrix)

    sizes = [len(encoder.encode(c.text)) for c in chunks]
    print(
        f"{name:<22} {len(chunks):>6} {sum(sizes) / len(sizes):>8.0f} {max(sizes):>8}"
        f" {hit_rate(results, 1):>6.0%} {hit_rate(results, 3):>6.0%} {hit_rate(results, 5):>6.0%}"
        f" {mrr(results):>6.2f}"
    )
    misses[name] = [r for r in results if r.rank is None or r.rank > 3]

if args.misses:
    for name, missed in misses.items():
        print(f"\n=== {name}: missed at k=3 ({len(missed)}) ===")
        for r in missed:
            where = f"rank {r.rank}" if r.rank else "not in top 10"
            print(f"  ✗ {r.question}  ({where}; top chunk: {r.top_chunk.label()})")
