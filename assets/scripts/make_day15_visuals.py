"""Generate the Day 15 chart from the relevance-gate measurement.

Run the measurement first, then this, from the repo root:
    python 15_Day_Grounded_Prompts_and_I_Dont_Know/code/2_relevance_gate.py
    python assets/scripts/make_day15_visuals.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "15_Day_Grounded_Prompts_and_I_Dont_Know" / "images" / "relevance_gate.png"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f2a37", "#5b6675", "#e6e9ee"
GATE = -9

data = json.loads((ROOT / ".cache" / "day15_gate.json").read_text(encoding="utf-8"))
groups = [g for g in data["scores"] if g != "answerable, as typed"]
labels = {"answerable, messy rewritten": "answerable (61)", "off-topic": "off-topic (8)", "near miss": "near miss (10)",
          "false premise": "false premise (6)", "partly answerable": "partly answerable (5)"}

fig, ax = plt.subplots(figsize=(9, 4.4), dpi=150)
rng = np.random.default_rng(7)
for row, name in enumerate(reversed(groups)):
    values = np.array(data["scores"][name])
    color = BLUE if data["should_pass"][name] else ORANGE
    ys = row + rng.uniform(-0.18, 0.18, len(values))
    ax.scatter(values, ys, s=46, color=color, edgecolor="white", linewidth=1.2, zorder=3)
ax.axvline(GATE, color=INK, linestyle="--", linewidth=1.2, zorder=2)
ax.text(GATE - 0.25, 0.5, f"gate at {GATE}:\nrefuse\nbelow", ha="right", va="center", fontsize=9.5, color=INK)
ax.set_xlim(-12, 9.5)
ax.set_yticks(range(len(groups)), [labels[g] for g in reversed(groups)])
ax.set_ylim(-0.6, len(groups) - 0.4)
ax.set_xlabel("Reranker score of the best chunk (higher = looks more relevant)", fontsize=10, color=MUTED)
ax.tick_params(colors=MUTED, labelsize=10)
ax.tick_params(axis="y", length=0, labelcolor=INK)
ax.grid(axis="x", color=GRID)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.scatter([], [], s=46, color=BLUE, label="should answer (fully, partly, or by correcting the question)")
ax.scatter([], [], s=46, color=ORANGE, label="should refuse")
ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=2, frameon=False, fontsize=9.5, handletextpad=0.3)
fig.suptitle("A reranker can spot off-topic questions, not missing facts",
             x=0.02, ha="left", fontsize=13.5, fontweight="bold", color=INK)
fig.text(0.02, 0.885, "Messy questions rewritten first (Day 12). Near misses score like real questions: "
         "they're on topic.", fontsize=10, color=MUTED)
fig.subplots_adjust(left=0.2, right=0.97, top=0.76, bottom=0.13)
fig.savefig(OUT, facecolor="white")
print(f"Wrote {OUT}")
