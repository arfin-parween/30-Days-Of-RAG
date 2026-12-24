"""Generate the Day 19 chart: which chunks can answer questions about a table.

Run the comparison first, then this, from the repo root:
    python 19_Day_Structured_Outputs_and_Tables/code/2_table_retrieval.py
    python assets/scripts/make_day19_visuals.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "19_Day_Structured_Outputs_and_Tables" / "images" / "table_chunks.png"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f2a37", "#5b6675", "#e6e9ee"

data = json.loads((ROOT / ".cache" / "day19_tables.json").read_text(encoding="utf-8"))
names = list(data)
ys = np.arange(len(names))[::-1]

fig, ax = plt.subplots(figsize=(9, 4.4), dpi=150)
for offset, key, color in ((0.19, "answer@1", BLUE), (-0.19, "complete@1", ORANGE)):
    values = [data[n][key] * 100 for n in names]
    ax.barh(ys + offset, values, height=0.36, color=color, zorder=3)
    for y, v in zip(ys + offset, values):
        ax.text(v + 1, y, f"{v:.0f}%", va="center", fontsize=9.5, color=INK)
for y, n in zip(ys, names):  # what it costs: tokens sent to the LLM per lookup
    ax.text(127, y, f"{data[n]['tokens']:.0f}", va="center", ha="right", fontsize=9.5, color=MUTED)
ax.text(127, ys[0] + 0.62, "tokens sent", va="center", ha="right", fontsize=9, color=MUTED)
ax.set_yticks(ys, names)
ax.set_xlim(0, 128)
ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
ax.set_xlabel("The top chunk can answer the question", fontsize=10, color=MUTED)
ax.tick_params(colors=MUTED, labelsize=10)
ax.tick_params(axis="y", length=0, labelcolor=INK)
ax.grid(axis="x", color=GRID)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.legend(handles=[Patch(color=BLUE, label="24 lookups (\"Who manages Porto?\")"),
                   Patch(color=ORANGE, label="6 whole-table questions (\"Which office is biggest?\")")],
          loc="lower center", bbox_to_anchor=(0.3, 1.0), ncol=2, frameon=False, fontsize=9.5)
fig.suptitle("Search a table row by row, then give the LLM the whole table",
             x=0.02, ha="left", fontsize=13.5, fontweight="bold", color=INK)
fig.text(0.02, 0.885, "3 tables (HTML, Markdown, PDF) among the course documents. Lookup: row, column name and value in one chunk.",
         fontsize=9.5, color=MUTED)
fig.subplots_adjust(left=0.33, right=0.97, top=0.76, bottom=0.13)
fig.savefig(OUT, facecolor="white")
print(f"Wrote {OUT}")
