"""Day 26 chart: what the reranker's candidates cost, and what a semantic cache's threshold risks.

Run from the repo root, after 26_Day_Caching_Latency_and_Cost/code/2_rerank_candidates.py and 3_caches.py:
    python assets/scripts/make_day26_visuals.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RERANK = json.loads((ROOT / ".cache" / "day26_rerank.json").read_text(encoding="utf-8"))
SEMANTIC = json.loads((ROOT / ".cache" / "day26_semantic.json").read_text(encoding="utf-8"))
OUT = ROOT / "26_Day_Caching_Latency_and_Cost" / "images" / "rerank_and_semantic_cache.png"

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#1f2a37", "#5b6675", "#e6e9ee"
NAMES = {0: "no reranker", 10: "10  (v2.5)", 20: "20  (v2.0-v2.4)"}

fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)

# Left: search time per setting, labelled with hit@1
rows = list(reversed(RERANK))
for y, row in enumerate(rows):
    color = AQUA if row["candidates"] == 10 else BLUE
    left.barh(y, row["total_ms"], height=0.6, color=color)
    left.text(row["total_ms"], y, f"  {row['total_ms']:.0f} ms · hit@1 {row['hit1']}/61",
              va="center", fontsize=9.5, color=INK)
left.set_yticks(range(len(rows)), [NAMES.get(r["candidates"], str(r["candidates"])) for r in rows],
                fontsize=9.5, color=INK)
left.set_xlim(0, 700)
left.set_xticks([0, 200, 400], ["0", "200 ms", "400 ms"])
left.set_title("Reranker candidates: search time (median)", loc="left", fontsize=11, color=INK)

# Right: correct and wrong reuses per threshold
rows = list(reversed(SEMANTIC))
h = 0.38
for y, row in enumerate(rows):
    wrong = row["wrong"] + row["loo_wrong"]
    right.barh(y + h / 2, row["correct"], height=h - 0.04, color=AQUA)
    right.barh(y - h / 2, wrong, height=h - 0.04, color=ORANGE)
    right.text(row["correct"], y + h / 2, f"  {row['correct']} right", va="center", fontsize=9, color=INK)
    right.text(wrong, y - h / 2, f"  {wrong} wrong", va="center", fontsize=9, color=INK)
right.set_yticks(range(len(rows)), [f"{r['threshold']:.2f}" for r in rows], fontsize=9.5, color=INK)
right.set_xlim(0, 30)
right.set_xticks([0, 10, 20], ["0", "10", "20"])
right.set_title("Semantic cache threshold: answers reused", loc="left", fontsize=11, color=INK)
right.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=AQUA), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
             labels=["right answer (of 71 paraphrases)", "wrong answer (paraphrases + other questions)"],
             loc="lower right", frameon=False, fontsize=9, labelcolor=INK)

for ax in (left, right):
    ax.tick_params(colors=MUTED, labelsize=9.5, length=0)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)

fig.suptitle("10 candidates rank as well as 20 in half the time; a safe semantic cache reuses few answers",
             x=0.02, ha="left", fontsize=14, fontweight="bold", color=INK)
fig.text(0.02, 0.88, "Left: the 61 questions of Weeks 1-2, on a laptop CPU. Right: bge-small embeddings; "
         "no wrong answer only from 0.92, where 6 of 71 paraphrases hit.", fontsize=9.5, color=MUTED)
fig.subplots_adjust(left=0.11, right=0.98, top=0.77, bottom=0.07, wspace=0.3)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor="white")
print(f"Wrote {OUT}")
