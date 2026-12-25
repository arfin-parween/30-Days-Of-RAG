"""Day 23 chart: v2, v2 with more sections, and v2 with the knowledge graph, from 3_graph_retrieval.py.

Run from the repo root, after 23_Day_GraphRAG_and_Knowledge_Graphs/code/3_graph_retrieval.py:
    python assets/scripts/make_day23_visuals.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = json.loads((ROOT / ".cache" / "day23_graph.json").read_text(encoding="utf-8"))
OUT = ROOT / "23_Day_GraphRAG_and_Knowledge_Graphs" / "images" / "graph_vs_chunks.png"

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#1f2a37", "#5b6675", "#e6e9ee"
ROWS = [("v2 top 3", "Ask My Docs v2\n(top 3 sections)", BLUE),
        ("v2 top 6", "v2, top 6 sections\n(just send more)", ORANGE),
        ("v2 + graph", "v2 + knowledge graph\n(top 3 + graph)", AQUA)]

fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), dpi=150, sharey=True)
for y, (key, label, color) in enumerate(reversed(ROWS)):
    done, n = DATA["multi-hop"][key]
    axes[0].barh(y, done / n * 100, height=0.6, color=color)
    axes[0].text(done / n * 100 + 2, y, f"{done}/{n}", va="center", fontsize=9.5, color=INK)
    got = sum(row[key][0] for row in DATA["global"].values())
    total = sum(row[key][1] for row in DATA["global"].values())
    axes[1].barh(y, got / total * 100, height=0.6, color=color)
    axes[1].text(got / total * 100 + 2, y, f"{got}/{total}", va="center", fontsize=9.5, color=INK)
    size = DATA["sizes"][key]
    axes[2].barh(y, size, height=0.6, color=color)
    axes[2].text(size + 80, y, f"{size:,}", va="center", fontsize=9.5, color=INK)
axes[0].set_yticks(range(len(ROWS)), [label for _, label, _ in reversed(ROWS)], fontsize=9.5, color=INK)
titles = ["Multi-hop: both sections retrieved", "Global: items and sections found", "Context, characters (mean)"]
for ax, title in zip(axes, titles):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.tick_params(colors=MUTED, labelsize=9.5, length=0)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
for ax in axes[:2]:
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
axes[2].set_xlim(0, 4600)
axes[2].set_xticks([0, 2000, 4000], ["0", "2,000", "4,000"])

fig.suptitle("A knowledge graph finds the second fact, with less context than sending more sections",
             x=0.02, ha="left", fontsize=14, fontweight="bold", color=INK)
fig.text(0.02, 0.885, "13 multi-hop and 4 global questions about the course documents, no LLM. "
         "The graph is handwritten (84 entities, 110 facts): an upper bound, like Day 20's descriptions.",
         fontsize=9.5, color=MUTED)
fig.subplots_adjust(left=0.15, right=0.97, top=0.76, bottom=0.08, wspace=0.12)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor="white")
print(f"Wrote {OUT}")
