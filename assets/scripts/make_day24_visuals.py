"""Day 24 chart: what the agent's extra steps buy and cost, from 2_replay_the_plans.py.

Run from the repo root, after 24_Day_Agentic_RAG/code/2_replay_the_plans.py:
    python assets/scripts/make_day24_visuals.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = json.loads((ROOT / ".cache" / "day24_agent.json").read_text(encoding="utf-8"))
OUT = ROOT / "24_Day_Agentic_RAG" / "images" / "agent_vs_pipelines.png"

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#1f2a37", "#5b6675", "#e6e9ee"
ROWS = [("v2", "Ask My Docs v2\n(one search)", BLUE),
        ("v2 + graph", "v2 + graph\n(Day 23, one search)", AQUA),
        ("agent (plans)", "agent\n(handwritten plans)", ORANGE)]

fig, axes = plt.subplots(1, 4, figsize=(13, 4.4), dpi=150, sharey=True)
for y, (key, label, color) in enumerate(reversed(ROWS)):
    d = DATA[key]
    values = [(d["multi"][0] / d["multi"][1] * 100, f"{d['multi'][0]}/{d['multi'][1]}"),
              (d["global"][0] / d["global"][1] * 100, f"{d['global'][0]}/{d['global'][1]}"),
              (d["calls"], f"{d['calls']:.1f}"),
              (d["reads"], f"{round(d['reads']):,}")]
    for ax, (value, text) in zip(axes, values):
        ax.barh(y, value, height=0.6, color=color)
        ax.text(value, y, f"  {text}", va="center", fontsize=9.5, color=INK)
axes[0].set_yticks(range(len(ROWS)), [label for _, label, _ in reversed(ROWS)], fontsize=9.5, color=INK)
titles = ["Multi-hop: both sections", "Global: items found", "LLM calls per question", "Characters the LLM reads"]
limits = [(125, [0, 50, 100], ["0%", "50%", "100%"]), (125, [0, 50, 100], ["0%", "50%", "100%"]),
          (4, [0, 1, 2, 3], ["0", "1", "2", "3"]), (11000, [0, 5000, 10000], ["0", "5,000", "10,000"])]
for ax, title, (limit, ticks, labels) in zip(axes, titles, limits):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlim(0, limit)
    ax.set_xticks(ticks, labels)
    ax.tick_params(colors=MUTED, labelsize=9.5, length=0)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)

fig.suptitle("A well-planned agent matches the graph pipeline, at three LLM calls instead of one",
             x=0.02, ha="left", fontsize=14, fontweight="bold", color=INK)
fig.text(0.02, 0.88, "The 17 Day 23 questions, no LLM: the agent's handwritten plans are replayed through the real tools "
         "(an upper bound). An agent re-reads its scratchpad at every step.", fontsize=9.5, color=MUTED)
fig.subplots_adjust(left=0.12, right=0.98, top=0.75, bottom=0.08, wspace=0.14)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor="white")
print(f"Wrote {OUT}")
