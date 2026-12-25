"""Day 21 chart: what Week 3 bought, Week 2 (v1.6) against v2.0, from the latest scorecard runs.

Run from the repo root, after 21_Day_Review_Ask_My_Docs_v2/code/1_scorecard.py:
    python assets/scripts/make_day21_visuals.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / ".cache" / "scorecards"
OUT = ROOT / "21_Day_Review_Ask_My_Docs_v2" / "images" / "week3_scorecard.png"

BLUE, AQUA, INK, MUTED, GRID = "#257de0", "#00b894", "#1f2a37", "#5b6675", "#e6e9ee"


def latest(name: str) -> dict:
    path = sorted(RUNS.glob(f"*-scorecard-{name}.json"))[-1]
    data = json.loads(path.read_text(encoding="utf-8"))
    return {f"{m['check']} · {m['name']}": (m["value"], m["n"]) for m in data["metrics"]}


week2, v2 = latest("week2"), latest("v2")


def combined(run, keys):
    return sum(run[k][0] for k in keys), sum(run[k][1] for k in keys)


retrieval = ["retrieval · everyday questions: hit@1", "retrieval · names and codes: hit@1",
             "retrieval · messy questions: hit@1"]
rows = [  # label, (week2 value, n), (v2 value, n)
    ("Week 1-2 questions (61)\nright section first", combined(week2, retrieval), combined(v2, retrieval)),
    ("Conversation follow-ups (22)\nright section first", week2["conversations · follow-ups: hit@1"],
     v2["conversations · follow-ups: hit@1"]),
    ("Table lookups (24)\nanswer in the top chunk", week2["tables · lookups: answer in the top chunk"],
     v2["tables · lookups: answer in the top chunk"]),
    ("Whole-table questions (6)\ncomplete table first", week2["tables · whole-table questions: complete table"],
     v2["tables · whole-table questions: complete table"]),
    ("Image questions (16)\nright section first", week2["images · image's section first"],
     v2["images · image's section first"]),
    ("Image questions (16)\nanswer in the context", week2["images · answer in the context"],
     v2["images · answer in the context"]),
]

fig, ax = plt.subplots(figsize=(10, 5.6), dpi=150)
for y, (label, (a, n), (b, _)) in enumerate(reversed(rows)):
    pa, pb = a / n * 100, b / n * 100
    ax.plot([pa, pb], [y, y], color=GRID, linewidth=6, solid_capstyle="round", zorder=1)
    ax.scatter([pa], [y], s=110, color=BLUE, zorder=3, edgecolor="white", linewidth=2)
    ax.scatter([pb], [y], s=110, color=AQUA, zorder=4, edgecolor="white", linewidth=2)
    if a == b:
        ax.text(pb + 3, y, f"{pb:.0f}% both", va="center", fontsize=9.5, color=INK)
    else:
        ax.text(pa - 3, y, f"{pa:.0f}%", va="center", ha="right", fontsize=9.5, color=MUTED)
        ax.text(pb + 3, y, f"{pb:.0f}%", va="center", fontsize=9.5, color=INK, fontweight="bold")
ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], fontsize=9.5, color=INK)
ax.set_xlim(-8, 118)
ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
ax.tick_params(colors=MUTED, labelsize=9.5, length=0)
ax.grid(axis="x", color=GRID)
ax.set_axisbelow(True)
for side in ("top", "right", "left", "bottom"):
    ax.spines[side].set_visible(False)

fig.suptitle("What Week 3 bought: the same retriever, six new eval sets", x=0.02, ha="left",
             fontsize=15, fontweight="bold", color=INK)
fig.text(0.02, 0.885, "Ask My Docs scorecard, no LLM. Week 2 = v1.6 (Day 14); v2.0 adds tables as rows, "
         "image descriptions and follow-up detection.", fontsize=9.5, color=MUTED)
handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=9, color=c) for c in (BLUE, AQUA)]
fig.legend(handles, ["Week 2 (v1.6)", "v2.0"], loc="upper left", bbox_to_anchor=(0.30, 0.86), ncol=2,
           frameon=False, fontsize=10)
fig.subplots_adjust(left=0.27, right=0.97, top=0.76, bottom=0.07)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor="white")
print(f"Wrote {OUT}")
