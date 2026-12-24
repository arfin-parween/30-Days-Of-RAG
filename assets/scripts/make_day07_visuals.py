"""Generate the Day 7 chart: best-chunk scores for answerable vs unanswerable questions.

Run from the repo root (uses the default local embedding model):
    python assets/scripts/make_day07_visuals.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "07_Day_Review_Ask_My_Docs_v1" / "code"))
from ask_my_docs import config  # noqa: E402
from ask_my_docs.evaluate import load_eval_set, load_unanswerable  # noqa: E402
from ask_my_docs.index import Index  # noqa: E402
from ask_my_docs.loaders import load_folder  # noqa: E402

OUT = ROOT / "07_Day_Review_Ask_My_Docs_v1" / "images" / "score_threshold.png"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f2a37", "#5b6675", "#e6e9ee"
THRESHOLD = 0.65

documents = load_folder(config.DATA_DIR)
index = Index.build(documents, name="data", quiet=True)
answerable = [h[0][1] for h in index.search_many([i["question"] for i in load_eval_set(documents)], 1)]
unanswerable = [h[0][1] for h in index.search_many([i["question"] for i in load_unanswerable()], 1)]

fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
rng = np.random.default_rng(7)  # small vertical jitter so dots don't hide each other
for y, scores, color, label in [(1, answerable, BLUE, "Answerable (33)"), (0, unanswerable, ORANGE, "Unanswerable (8)")]:
    ax.scatter(scores, y + rng.uniform(-0.13, 0.13, len(scores)), s=70, color=color,
               edgecolor="white", linewidth=1.5, zorder=3)

ax.axvline(THRESHOLD, color=INK, linewidth=1.2, linestyle=(0, (4, 3)), zorder=2)
lost = sum(s < THRESHOLD for s in answerable)
caught = sum(s < THRESHOLD for s in unanswerable)
ax.text(THRESHOLD + 0.004, 0.6, f"min_score = {THRESHOLD}: refuses everything left of the line",
        ha="left", fontsize=10, color=INK)
ax.text(THRESHOLD + 0.004, 0.42, f"{caught} of 8 unanswerable questions, but also {lost} of 33 answerable ones",
        ha="left", fontsize=10, color=MUTED)

ax.set_yticks([1, 0], ["Answerable (33)", "Unanswerable (8)"], fontsize=11, color=INK)
ax.set_ylim(-0.4, 1.4)
ax.set_xlim(0.5, 0.9)
ax.set_xlabel("Similarity of the best retrieved chunk", fontsize=10, color=MUTED)
ax.tick_params(axis="x", colors=MUTED, labelsize=10)
ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color=GRID)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
fig.suptitle("Retrieval scores can't tell answerable questions from unanswerable ones",
             x=0.02, ha="left", fontsize=13.5, fontweight="bold", color=INK)
fig.text(0.02, 0.875, f"{config.CHUNKER}, {config.EMBED_MODEL}. Each dot is one question from the eval set.",
         fontsize=10, color=MUTED)
fig.subplots_adjust(left=0.2, right=0.97, top=0.8, bottom=0.17)
fig.savefig(OUT, facecolor="white")
print(f"Wrote {OUT}")
