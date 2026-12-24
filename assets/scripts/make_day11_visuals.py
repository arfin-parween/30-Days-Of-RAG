"""Generate the Day 11 chart: accuracy vs latency, with and without a reranker.

Runs the real eval on both eval sets (49 questions), one question at a time.
Run from the repo root:
    python assets/scripts/make_day11_visuals.py
"""

import statistics
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "11_Day_Rerankers" / "code"))
from ask_my_docs import config  # noqa: E402
from ask_my_docs.evaluate import is_hit, load_eval_set  # noqa: E402
from ask_my_docs.hybrid import HybridStore  # noqa: E402
from ask_my_docs.loaders import load_folder  # noqa: E402
from ask_my_docs.metadata import attach_catalog  # noqa: E402
from ask_my_docs.rerank import RerankStore, cross_encoder  # noqa: E402
from ask_my_docs.vectorstore import ChromaStore  # noqa: E402

OUT = ROOT / "11_Day_Rerankers" / "images" / "rerank_tradeoff.png"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f2a37", "#5b6675", "#e6e9ee"

documents = attach_catalog(load_folder(config.DATA_DIR))
store = ChromaStore(name="data-day11")
store.sync(documents, quiet=True)
items = load_eval_set(documents) + load_eval_set(documents, config.EVAL_DIR / "exact_terms.jsonl")
cross_encoder()


def run(retriever):
    for item in items[:5]:  # warm up, untimed
        retriever.search(item["question"], 3)
    hits1, times = 0, []
    for item in items:
        start = time.perf_counter()
        hits = retriever.search(item["question"], 3)
        times.append(time.perf_counter() - start)
        hits1 += is_hit(hits[0][0], item)
    return statistics.median(times) * 1000, hits1 / len(items) * 100


first = {name: run(RerankStore(HybridStore(store, mode), enabled=False))
         for name, mode in (("vector", "vector"), ("hybrid", "hybrid"))}
counts = [3, 5, 10, 20, 34]
reranked = [run(RerankStore(HybridStore(store, "hybrid"), candidates=c)) for c in counts]
print(first, list(zip(counts, reranked)))

fig, ax = plt.subplots(figsize=(9, 4.4), dpi=150)
xs, ys = zip(*reranked)
ax.plot(xs, ys, color=ORANGE, linewidth=2, marker="o", markersize=8, markeredgecolor="white",
        markeredgewidth=1.5, zorder=3, label="Hybrid + reranker (label = candidates reranked)")
label_pos = {20: ((-4, 9), "right"), 34: ((4, 9), "left")}
for c, x, y in zip(counts, xs, ys):
    offset, ha = label_pos.get(c, ((0, 9), "center"))
    ax.annotate(str(c), (x, y), textcoords="offset points", xytext=offset, ha=ha, fontsize=10, color=INK)
fx, fy = zip(*first.values())
ax.scatter(fx, fy, s=70, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3, label="No reranker")
for name, (x, y) in first.items():
    offset, ha = ((-9, -4), "right") if name == "vector" else ((9, -4), "left")
    ax.annotate(name, (x, y), textcoords="offset points", xytext=offset, ha=ha, fontsize=10, color=INK)

ax.set_xscale("log")
ax.set_xticks([10, 30, 100, 300, 1000], ["10 ms", "30 ms", "100 ms", "300 ms", "1 s"])
ax.minorticks_off()
ax.set_xlim(6, 1500)
ax.set_ylim(70, 102)
ax.set_yticks([70, 80, 90, 100], ["70%", "80%", "90%", "100%"])
ax.set_xlabel("Retrieval time per question (median, laptop CPU)", fontsize=10, color=MUTED)
ax.set_ylabel("Right chunk ranked #1 (hit@1)", fontsize=10, color=MUTED)
ax.tick_params(colors=MUTED, labelsize=10)
ax.grid(color=GRID)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(GRID)
fig.legend(loc="upper left", bbox_to_anchor=(0.075, 0.845), ncol=2, frameon=False, fontsize=10, labelcolor=INK)
fig.suptitle("A reranker buys about 14 points of hit@1 for a few hundred milliseconds",
             x=0.02, ha="left", fontsize=13.5, fontweight="bold", color=INK)
fig.text(0.02, 0.875, f"All {len(items)} eval questions. Reranker: {config.RERANK_MODEL}.", fontsize=10, color=MUTED)
fig.subplots_adjust(left=0.09, right=0.97, top=0.72, bottom=0.14)
fig.savefig(OUT, facecolor="white")
print(f"Wrote {OUT}")
