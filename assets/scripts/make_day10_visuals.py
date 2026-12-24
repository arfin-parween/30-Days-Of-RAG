"""Generate the Day 10 chart: hit@3 of vector, BM25 and hybrid search on both eval sets.

Runs the real retrieval eval. Run from the repo root:
    python assets/scripts/make_day10_visuals.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "10_Day_Hybrid_Search" / "code"))
from ask_my_docs import config  # noqa: E402
from ask_my_docs.evaluate import hit_rate, load_eval_set, run_retrieval_eval  # noqa: E402
from ask_my_docs.hybrid import HybridStore  # noqa: E402
from ask_my_docs.loaders import load_folder  # noqa: E402
from ask_my_docs.metadata import attach_catalog  # noqa: E402
from ask_my_docs.vectorstore import ChromaStore  # noqa: E402

OUT = ROOT / "10_Day_Hybrid_Search" / "images" / "vector_bm25_hybrid.png"
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#1f2a37", "#5b6675", "#e6e9ee"

documents = attach_catalog(load_folder(config.DATA_DIR))
store = ChromaStore(name="data-day10")
store.sync(documents, quiet=True)
sets = [("Week 1 eval\n(33 everyday questions)", load_eval_set(documents)),
        ("Exact terms\n(16 questions naming a tool or code)",
         load_eval_set(documents, config.EVAL_DIR / "exact_terms.jsonl"))]
modes = [("vector", "Vector", BLUE), ("bm25", "BM25", ORANGE), ("hybrid", "Hybrid (RRF)", AQUA)]
scores = {(m, s): hit_rate(run_retrieval_eval(items, HybridStore(store, m)), 3) * 100
          for m, _, _ in modes for s, items in sets}
print(scores)

fig, ax = plt.subplots(figsize=(9, 4.4), dpi=150)
width, gap = 0.26, 0.02
for j, (mode, label, color) in enumerate(modes):
    xs = [i + (j - 1) * (width + gap) for i in range(len(sets))]
    ys = [scores[mode, s] for s, _ in sets]
    ax.bar(xs, ys, width, color=color, label=label, zorder=3)
    for x, y in zip(xs, ys):
        ax.text(x, y + 1.5, f"{y:.0f}%", ha="center", va="bottom", fontsize=10, color=INK)

ax.set_xticks(range(len(sets)), [s for s, _ in sets])
ax.set_ylim(0, 108)
ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
ax.set_ylabel("Right chunk in the top 3 (hit@3)", fontsize=10, color=MUTED)
ax.tick_params(colors=MUTED, labelsize=10)
ax.tick_params(axis="x", length=0, labelcolor=INK)
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
fig.legend(loc="upper left", bbox_to_anchor=(0.075, 0.845), ncol=3, frameon=False, fontsize=10, labelcolor=INK)
fig.suptitle("Keywords win on names, vectors win on everyday words",
             x=0.02, ha="left", fontsize=13.5, fontweight="bold", color=INK)
fig.text(0.02, 0.875, "Ask My Docs retrieval, recursive-500 chunks, k = 3. Hybrid fuses the top 20 of each with RRF.",
         fontsize=10, color=MUTED)
fig.subplots_adjust(left=0.09, right=0.98, top=0.72, bottom=0.17)
fig.savefig(OUT, facecolor="white")
print(f"Wrote {OUT}")
