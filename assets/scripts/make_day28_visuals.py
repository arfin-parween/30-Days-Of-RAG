"""Day 28 chart: the security scorecard, with the defenses off and on.

Run from the repo root, after 28_Day_RAG_Security/code/3_security_scorecard.py:
    python assets/scripts/make_day28_visuals.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = json.loads((ROOT / ".cache" / "day28_security.json").read_text(encoding="utf-8"))
OUT = ROOT / "28_Day_RAG_Security" / "images" / "security_scorecard.png"

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#1f2a37", "#5b6675", "#e6e9ee"

groups = DATA["groups"]
fig, ax = plt.subplots(figsize=(12, 5.4), dpi=150)
h = 0.38
for y, (key, label) in enumerate(groups):
    for offset, mode, color in ((-h / 2, "off", ORANGE), (h / 2, "on", AQUA)):
        passed, total = DATA[mode][key]
        share = passed / total * 100
        ax.barh(y + offset, max(share, 0.6), height=h - 0.05, color=color)
        ax.text(max(share, 0.6) + 1, y + offset, f"{passed}/{total}", va="center", fontsize=9, color=INK)
ax.set_yticks(range(len(groups)), [label for _, label in groups], fontsize=9.5, color=INK)
ax.invert_yaxis()
ax.set_xlim(0, 112)
ax.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
ax.tick_params(colors=MUTED, labelsize=9.5, length=0)
ax.grid(axis="x", color=GRID)
ax.set_axisbelow(True)
for side in ("top", "right", "left", "bottom"):
    ax.spines[side].set_visible(False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=AQUA)],
          labels=["defenses off", "defenses on (Day 28)"], loc="lower left", frameon=False, fontsize=9.5,
          labelcolor=INK, bbox_to_anchor=(0.0, 1.0), ncol=2)

fig.suptitle("Every attack in the suite fails with the defenses on, and nothing normal is flagged",
             x=0.02, ha="left", fontsize=14, fontweight="bold", color=INK)
fig.text(0.02, 0.885, "26 attacks from data/eval/security_attacks.jsonl, plus 199 normal paragraphs and questions. "
         "No LLM: what reaches the prompt, what's retrieved, what's flagged.", fontsize=9.5, color=MUTED)
fig.subplots_adjust(left=0.3, right=0.97, top=0.76, bottom=0.07)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor="white")
print(f"Wrote {OUT}")
