"""Generate the Day 18 chart: how each search strategy handles follow-ups and topic switches.

Run the comparison first, then this, from the repo root:
    python 18_Day_Conversational_RAG/code/2_compare_strategies.py
    python assets/scripts/make_day18_visuals.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "18_Day_Conversational_RAG" / "images" / "follow_up_strategies.png"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f2a37", "#5b6675", "#e6e9ee"

data = json.loads((ROOT / ".cache" / "day18_strategies.json").read_text(encoding="utf-8"))
names = [n for n in data if not n.startswith("condense")]
ys = np.arange(len(names))[::-1]

fig, ax = plt.subplots(figsize=(9, 4.4), dpi=150)
for offset, kind, color in ((0.19, "follow-up", BLUE), (-0.19, "switch", ORANGE)):
    values = [data[n][kind] * 100 for n in names]
    ax.barh(ys + offset, values, height=0.36, color=color, zorder=3)
    for y, v in zip(ys + offset, values):
        ax.text(v + 1, y, f"{v:.0f}%", va="center", fontsize=9.5, color=INK)
ax.set_yticks(ys, names)
ax.set_xlim(0, 112)
ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
ax.set_xlabel("Right section retrieved first (hit@1)", fontsize=10, color=MUTED)
ax.tick_params(colors=MUTED, labelsize=10)
ax.tick_params(axis="y", length=0, labelcolor=INK)
ax.grid(axis="x", color=GRID)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.legend(handles=[Patch(color=BLUE, label="22 follow-ups (\"And in Paris?\")"),
                   Patch(color=ORANGE, label="2 topic switches (\"Thanks! Different topic: ...\")")],
          loc="lower center", bbox_to_anchor=(0.3, 1.0), ncol=2, frameon=False, fontsize=9.5)
fig.suptitle("Follow-ups need the conversation; topic switches need to forget it",
             x=0.02, ha="left", fontsize=13.5, fontweight="bold", color=INK)
fig.text(0.02, 0.885, "8 conversations, Ask My Docs retriever. One follow-up is about 5 points.",
         fontsize=10, color=MUTED)
fig.subplots_adjust(left=0.29, right=0.97, top=0.76, bottom=0.13)
fig.savefig(OUT, facecolor="white")
print(f"Wrote {OUT}")
