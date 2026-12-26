"""Day 30 chart: the whole course in one scorecard, Week 1 -> Week 2 -> Week 3.

Run from the repo root, after 30_Day_Capstone_and_What_to_Learn_Next/code/1_the_journey.py:
    python assets/scripts/make_day30_visuals.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RUNS = json.loads((ROOT / ".cache" / "day30_journey.json").read_text(encoding="utf-8"))
OUT = ROOT / "30_Day_Capstone_and_What_to_Learn_Next" / "images" / "the_journey.png"

INK, MUTED, GRID = "#1f2a37", "#5b6675", "#e6e9ee"
SHADES = ["#9cc5f2", "#4f95e6", "#1a4f8f"]  # one hue, light -> dark: the weeks are in order

ROWS = [  # (metric key, label)
    ("retrieval · everyday questions: hit@1", "Everyday questions: right section first"),
    ("retrieval · names and codes: hit@1", "Names and codes: right section first"),
    ("retrieval · messy questions: hit@1", "Messy questions: right section first"),
    ("conversations · follow-ups: hit@1", "Follow-up questions: right section first"),
    ("tables · lookups: answer in the top chunk", "Table lookups: answer in the top chunk"),
    ("images · image's section first", "Image questions: right section first"),
    ("images · answer in the context", "Image questions: answer in the context"),
]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK})
fig, ax = plt.subplots(figsize=(11, 5.6), dpi=150)
fig.subplots_adjust(left=0.30, right=0.93, top=0.74, bottom=0.10)

for y, (key, label) in enumerate(ROWS):
    shares = [run["metrics"][key][0] / run["metrics"][key][1] * 100 for run in RUNS]
    ax.plot([min(shares), max(shares)], [y, y], color=GRID, linewidth=6, solid_capstyle="round", zorder=1)
    for share, color in zip(shares, SHADES):
        ax.scatter(share, y, s=110, color=color, edgecolor="white", linewidth=2, zorder=3)
    value, n = RUNS[-1]["metrics"][key][:2]
    ax.text(103, y, f"{value}/{n}", va="center", color=INK, fontsize=9.5)

ax.set_yticks(range(len(ROWS)), [label for _, label in ROWS], color=INK)
ax.invert_yaxis()
ax.set_xlim(-2, 112)
ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], color=MUTED)
ax.grid(axis="x", color=GRID, linewidth=1)
ax.set_axisbelow(True)
ax.tick_params(length=0)
for spine in ax.spines.values():
    spine.set_visible(False)

handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=9, markerfacecolor=c, markeredgecolor="white",
                      markeredgewidth=1.5, label=f"{run['label']}") for c, run in zip(SHADES, RUNS)]
labels = ["Week 1: v1, vectors only", "Week 2: + hybrid, reranker, parents", "Week 3: + tables, images, follow-ups"]
fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.02, 0.83), ncol=3, frameon=False, fontsize=9.5,
           handletextpad=0.3, columnspacing=1.6)
fig.suptitle("Ask My Docs, Week 1 to Week 3: the same questions, more of them answered", x=0.02, ha="left",
             fontsize=14, fontweight="bold", color=INK, y=0.97)
fig.text(0.02, 0.88, "Day 21's scorecard on all the course documents, no LLM. Counts on the right are Week 3's. "
         "Week 4 changed how the app runs, not what it retrieves.\nA hidden dot means two weeks scored the same (Week 2 = Week 3 in the top three rows).", color=MUTED, fontsize=9.5, va="center")
fig.savefig(OUT)
print(f"saved {OUT.relative_to(ROOT).as_posix()}")
