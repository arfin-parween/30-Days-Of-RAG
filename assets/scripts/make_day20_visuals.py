"""Generate the Day 20 chart: alt text, descriptions and CLIP on 16 questions about images.

Run the comparison first, then this, from the repo root:
    python 20_Day_Multimodal_RAG/code/2_image_retrieval.py
    python assets/scripts/make_day20_visuals.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "20_Day_Multimodal_RAG" / "images" / "image_retrieval.png"
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#1f2a37", "#5b6675", "#e6e9ee"

data = json.loads((ROOT / ".cache" / "day20_images.json").read_text(encoding="utf-8"))
alt, desc, clip = data["alt text only (v1.11)"], data["+ descriptions (hand-written)"], data["CLIP (question vs pixels)"]
groups = ["Among the 7 images:\nright image first", "Full index:\nright section first", "Answer in the\ncontext (top 3)"]
series = [("alt text only (v1.11)", BLUE, [alt["among"], alt["at1"], alt["answer"]]),
          ("+ descriptions (hand-written)", AQUA, [desc["among"], desc["at1"], desc["answer"]]),
          ("CLIP: question vs pixels", ORANGE, [clip["among"], None, None])]

fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
x = np.arange(len(groups))
width = 0.25
for i, (label, color, values) in enumerate(series):
    for g, v in enumerate(values):
        if v is None:
            continue
        pos = x[g] + (i - 1) * width
        ax.bar(pos, v * 100, width * 0.92, color=color, zorder=3)
        ax.text(pos, v * 100 + 2, f"{v:.0%}", ha="center", fontsize=9.5, color=INK)
ax.text(x[1] + width, 4, "CLIP:\nimages\nonly", ha="center", fontsize=8.5, color=MUTED)
ax.text(x[2] + width, 4, "CLIP:\nno text\nto give", ha="center", fontsize=8.5, color=MUTED)
ax.set_xlim(-0.5, 2.5)
ax.set_xticks(x, groups, fontsize=10, color=INK)
ax.set_ylim(0, 112)
ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
ax.tick_params(colors=MUTED, labelsize=10, length=0)
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.legend(handles=[Patch(color=c, label=l) for l, c, _ in series],
          loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=9.5)
fig.suptitle("Describe your images, or the LLM never sees what's in them",
             x=0.02, ha="left", fontsize=13.5, fontweight="bold", color=INK)
fig.text(0.02, 0.885, "16 questions answered only by 7 images (diagram, chart, screenshot, scan...), among the course documents.",
         fontsize=9.5, color=MUTED)
fig.subplots_adjust(left=0.07, right=0.98, top=0.76, bottom=0.16)
fig.savefig(OUT, facecolor="white")
print(f"Wrote {OUT}")
