"""Generate the Day 17 chart: how well metrics without an LLM agree with people.

Run the metrics first, then this, from the repo root:
    python 17_Day_Evaluating_RAG/code/1_metrics_without_an_llm.py
    python assets/scripts/make_day17_visuals.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "17_Day_Evaluating_RAG" / "code"))
from ask_my_docs.metrics import agreement  # noqa: E402

OUT = ROOT / "17_Day_Evaluating_RAG" / "images" / "metric_agreement.png"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f2a37", "#5b6675", "#e6e9ee"

rows = json.loads((ROOT / ".cache" / "day17_metrics.json").read_text(encoding="utf-8"))
items = [json.loads(line) for line in (ROOT / "data" / "eval" / "judged_answers.jsonl")
         .read_text(encoding="utf-8").splitlines() if line.strip()]
metrics = list(rows[0])
labels = {m: m.replace(" (Days 7, 15)", "").replace(" (Day 15)", "").replace(" (Day 16)", "") for m in metrics}
groups = [("correct", metrics[:3], BLUE), ("faithful", metrics[3:], ORANGE)]

fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
y, ticks, names = 0, [], []
for label, group, color in groups:
    human = [i[label] for i in items]
    for m in group:
        a = agreement([r[m] for r in rows], human)
        ax.barh(y, a.kappa, height=0.62, color=color, zorder=3)
        ax.text(max(a.kappa, 0) + 0.015, y, f"κ {a.kappa:.2f} · {a.accuracy:.0%} agree · {a.false_pass} false passes",
                va="center", fontsize=9.5, color=INK)
        ticks.append(y)
        names.append(labels[m])
        y -= 1
    y -= 0.6
ax.axvline(0, color=INK, linewidth=1)
ax.set_yticks(ticks, names)
ax.set_xlim(-0.25, 1.0)
ax.set_xlabel("Cohen's kappa with human labels (0 = chance, 1 = perfect agreement)", fontsize=10, color=MUTED)
ax.tick_params(colors=MUTED, labelsize=10)
ax.tick_params(axis="y", length=0, labelcolor=INK)
ax.grid(axis="x", color=GRID)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.legend(handles=[Patch(color=BLUE, label="judging correctness (20 right, 16 wrong)"),
                   Patch(color=ORANGE, label="judging faithfulness (21 faithful, 15 not)")],
          loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=2, frameon=False, fontsize=9.5)
fig.suptitle("Metrics without an LLM agree with people only a little",
             x=0.02, ha="left", fontsize=13.5, fontweight="bold", color=INK)
fig.text(0.02, 0.885, "36 answers labelled by a person, scored by each metric (Day 17, script 1)",
         fontsize=10, color=MUTED)
fig.subplots_adjust(left=0.28, right=0.97, top=0.76, bottom=0.13)
fig.savefig(OUT, facecolor="white")
print(f"Wrote {OUT}")
