"""Generate the Day 8 chart: query time of brute force vs HNSW as the collection grows.

Runs the real benchmark from 1_brute_force_vs_hnsw.py (takes a few minutes).
Run from the repo root:
    python assets/scripts/make_day08_visuals.py
"""

import importlib
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import chromadb
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "08_Day_Vector_Databases" / "code"))
bench = importlib.import_module("1_brute_force_vs_hnsw")

OUT = ROOT / "08_Day_Vector_Databases" / "images" / "brute_force_vs_hnsw.png"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f2a37", "#5b6675", "#e6e9ee"

client = chromadb.PersistentClient(path=str(ROOT / ".cache" / "day08_benchmark"))
sizes = [1_000, 3_000, 10_000, 30_000, 100_000]
rows = [bench.benchmark(n, client) for n in sizes]
for r in rows:
    print(r)

fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
for key, color, label in [("brute_ms", BLUE, "Brute force (matrix @ q)"), ("hnsw_ms", ORANGE, "HNSW (Chroma)")]:
    ys = [r[key] for r in rows]
    ax.plot(sizes, ys, color=color, linewidth=2, marker="o", markersize=7,
            markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    ax.text(sizes[-1] * 1.12, ys[-1], f"{label}\n{ys[-1]:.1f} ms", va="center", fontsize=10, color=INK)

ax.set_xscale("log")
ax.set_xticks(sizes, ["1k", "3k", "10k", "30k", "100k"])
ax.set_xlim(800, 100_000 * 5)
ax.set_ylim(0, max(r["brute_ms"] for r in rows) * 1.15)
ax.set_xlabel("Vectors in the collection (384 dimensions)", fontsize=10, color=MUTED)
ax.set_ylabel("Milliseconds per question (median)", fontsize=10, color=MUTED)
ax.tick_params(colors=MUTED, labelsize=10)
ax.grid(color=GRID)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(GRID)
recall = math.floor(min(r["recall"] for r in rows) * 1000) / 10  # round down, never up
fig.suptitle("Brute force slows down as the collection grows; HNSW barely does",
             x=0.02, ha="left", fontsize=13.5, fontweight="bold", color=INK)
fig.text(0.02, 0.875, f"Synthetic embedding-like vectors, 200 questions each. HNSW found at least {recall:.1f}% "
         "of the true top 10 at every size.", fontsize=10, color=MUTED)
fig.subplots_adjust(left=0.09, right=0.97, top=0.8, bottom=0.14)
fig.savefig(OUT, facecolor="white")
print(f"Wrote {OUT}")
