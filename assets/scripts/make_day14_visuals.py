"""Generate the Day 14 chart from the latest Week 2 scorecard.

Run the scorecard first, then this, from the repo root:
    python 14_Day_Review_Retrieval_Strategies/code/1_scorecard.py
    python assets/scripts/make_day14_visuals.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "14_Day_Review_Retrieval_Strategies" / "images" / "week2_ladder.png"
BLUE, GREY, INK, MUTED, GRID = "#257de0", "#c9d0da", "#1f2a37", "#5b6675", "#e6e9ee"

latest = sorted((ROOT / ".cache" / "scorecards").glob("*-week2-ladder.json"))[-1]
rows = json.loads(latest.read_text(encoding="utf-8"))
print(f"Using {latest.name}")

fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
labels = [f"{r['step']}  ({r['day']})" for r in rows]
values = [r["hit@1"] * 100 for r in rows]
ys = list(range(len(rows)))[::-1]
best = max(values)
ax.barh(ys, values, height=0.6, color=[BLUE if v == best else "#8fb9ec" for v in values], zorder=3)
for y, v, r in zip(ys, values, rows):
    ax.text(v + 0.6, y, f"{v:.0f}%", va="center", fontsize=10.5, fontweight="bold", color=INK)
    ax.text(1.13, y, f"{r['ms']:.0f} ms · {r['context']:,.0f} chars", va="center", fontsize=9.5, color=MUTED,
            transform=ax.get_yaxis_transform())

ax.set_yticks(ys, labels)
ax.set_xlim(60, 100)
ax.set_xticks([60, 70, 80, 90, 100], ["60%", "70%", "80%", "90%", "100%"])
ax.set_xlabel("Right chunk ranked #1 (hit@1), all 61 eval questions", fontsize=10, color=MUTED)
ax.tick_params(colors=MUTED, labelsize=10)
ax.tick_params(axis="y", length=0, labelcolor=INK)
ax.grid(axis="x", color=GRID)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.text(1.13, len(rows) - 0.35, "time · context", fontsize=9.5, color=MUTED, fontweight="bold",
        transform=ax.get_yaxis_transform())
fig.suptitle("Week 2: from 80% to 98% hit@1, one technique at a time",
             x=0.02, ha="left", fontsize=13.5, fontweight="bold", color=INK)
fig.text(0.02, 0.885, "Each row adds one technique to the row above. The x-axis starts at 60%.",
         fontsize=10, color=MUTED)
fig.subplots_adjust(left=0.40, right=0.74, top=0.80, bottom=0.13)
fig.savefig(OUT, facecolor="white")
print(f"Wrote {OUT}")
