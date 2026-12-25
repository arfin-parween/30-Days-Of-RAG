"""Day 22 chart: framework defaults against Ask My Docs v2, from 3_frameworks_vs_ask_my_docs.py.

Run from the repo root, after 22_Day_RAG_with_LangChain_and_LlamaIndex/code/3_frameworks_vs_ask_my_docs.py:
    python assets/scripts/make_day22_visuals.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
DATA = json.loads((ROOT / ".cache" / "day22_frameworks.json").read_text(encoding="utf-8"))
OUT = ROOT / "22_Day_RAG_with_LangChain_and_LlamaIndex" / "images" / "frameworks_vs_ask_my_docs.png"

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#1f2a37", "#5b6675", "#e6e9ee"
SETS = ["retrieval · everyday questions: hit@1", "retrieval · names and codes: hit@1",
        "retrieval · messy questions: hit@1"]
ROWS = [("LC tutorial", "LangChain tutorial\n(1,000-char chunks, vectors)", ORANGE),
        ("LI defaults", "LlamaIndex defaults\n(1,024-token nodes, vectors)", ORANGE),
        ("LC + v2", "LangChain +\nAsk My Docs retriever", AQUA),
        ("LI + v2", "LlamaIndex +\nAsk My Docs retriever", AQUA),
        ("v2", "Ask My Docs v2\n(hybrid + rerank → parents)", BLUE)]

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.2), dpi=150, sharey=True,
                                  gridspec_kw={"width_ratios": [1.15, 1]})
for y, (key, label, color) in enumerate(reversed(ROWS)):
    metrics = DATA[key]["metrics"]
    right_n = sum(metrics[s][0] for s in SETS)
    total = sum(metrics[s][1] for s in SETS)
    share = right_n / total * 100
    left.barh(y, share, height=0.62, color=color)
    left.text(share + 1.5, y, f"{share:.0f}%  ({right_n}/{total})", va="center", fontsize=9.5, color=INK)
    chars = DATA[key]["info"]["context characters (mean)"]
    right.barh(y, chars, height=0.62, color=color)
    right.text(chars + 120, y, f"{chars:,}", va="center", fontsize=9.5, color=INK)
left.set_yticks(range(len(ROWS)), [label for _, label, _ in reversed(ROWS)], fontsize=9.5, color=INK)
left.set_xlim(0, 125)
left.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
left.set_title("Right section first, 61 questions", loc="left", fontsize=11, color=INK)
right.set_xlim(0, 8500)
right.set_xticks([0, 2000, 4000, 6000, 8000], ["0", "2,000", "4,000", "6,000", "8,000"])
right.set_title("Context sent to the LLM, characters (mean)", loc="left", fontsize=11, color=INK)
for ax in (left, right):
    ax.tick_params(colors=MUTED, labelsize=9.5, length=0)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)

fig.suptitle("The framework isn't the retriever: the same documents, five pipelines", x=0.02, ha="left",
             fontsize=15, fontweight="bold", color=INK)
fig.text(0.02, 0.885, "3 results per question, no LLM. Framework defaults search with vectors only; "
         "with the Ask My Docs retriever plugged in, both frameworks score exactly like v2.", fontsize=9.5, color=MUTED)
fig.legend([Patch(color=c) for c in (ORANGE, AQUA, BLUE)],
           ["framework defaults", "framework + Ask My Docs retriever", "Ask My Docs v2, no framework"],
           loc="upper left", bbox_to_anchor=(0.2, 0.86), ncol=3, frameon=False, fontsize=9.5)
fig.subplots_adjust(left=0.2, right=0.97, top=0.72, bottom=0.07, wspace=0.08)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor="white")
print(f"Wrote {OUT}")
