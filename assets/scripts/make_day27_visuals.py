"""Day 27 chart: one traced search as a waterfall, and the quality signal the traces carry.

Run from the repo root, after 27_Day_Observability_and_Tracing/code/2_trace_the_eval_sets.py:
    python assets/scripts/make_day27_visuals.py
"""

import json
import random
import statistics
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
TRACES = [json.loads(line) for line in
          (ROOT / ".cache" / "traces" / "day27_eval.jsonl").read_text(encoding="utf-8").splitlines() if line]
SIGNALS = json.loads((ROOT / ".cache" / "day27_signals.json").read_text(encoding="utf-8"))
OUT = ROOT / "27_Day_Observability_and_Tracing" / "images" / "trace_and_signal.png"

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#1f2a37", "#5b6675", "#e6e9ee"

fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150, gridspec_kw={"width_ratios": [1.1, 1]})

# Left: the trace with the median duration, as a tracing UI draws it
typical = sorted(TRACES, key=lambda t: t["duration_ms"])[len(TRACES) // 2]
depth, rows = {None: -1}, []
for s in typical["spans"]:
    depth[s["span_id"]] = depth[s["parent_id"]] + 1
    rows.append(s)
for y, s in enumerate(rows):
    color = ORANGE if s["name"] == "rerank" else BLUE if depth[s["span_id"]] < 2 else AQUA
    left.barh(y, max(s["duration_ms"], 0.8), left=s["start_ms"], height=0.6, color=color)
    value = f"{s['duration_ms']:.1f} ms" if s["duration_ms"] < 10 else f"{s['duration_ms']:.0f} ms"
    left.text(s["start_ms"] + max(s["duration_ms"], 0.8) + 2, y, value, va="center", fontsize=9, color=INK)
left.set_yticks(range(len(rows)), ["   " * depth[s["span_id"]] + s["name"] for s in rows], fontsize=9.5, color=INK)
for label in left.get_yticklabels():
    label.set_horizontalalignment("left")
left.tick_params(axis="y", pad=95)
left.invert_yaxis()
left.set_xlim(0, typical["duration_ms"] * 1.18)
left.set_xlabel("milliseconds since the request started", fontsize=9.5, color=MUTED)
left.set_title(f"One traced search: {typical['spans'][0]['attributes']['question']!r}",
               loc="left", fontsize=11, color=INK)

# Right: the best source's reranker score, every traced search, by kind of question
groups = list(SIGNALS)
random.seed(1)
for y, group in enumerate(groups):
    values = SIGNALS[group]
    color = BLUE if group == "answerable" else ORANGE
    right.scatter(values, [y + random.uniform(-0.18, 0.18) for _ in values], s=22, color=color,
                  edgecolors="white", linewidths=0.6, zorder=3)
    median = statistics.median(values)
    right.plot([median, median], [y - 0.32, y + 0.32], color=INK, linewidth=2, zorder=4)
    right.text(9.6, y, f"median {median:.1f}", va="center", fontsize=9, color=INK)
right.axvline(0, color=MUTED, linewidth=1, linestyle=(0, (3, 3)), zorder=2)
right.set_yticks(range(len(groups)), [f"{g} ({len(SIGNALS[g])})" for g in groups], fontsize=9.5, color=INK)
right.invert_yaxis()
right.set_xlim(-12, 13.5)
right.set_xticks([-10, -5, 0, 5])
right.set_xlabel("reranker score of the best source", fontsize=9.5, color=MUTED)
right.set_title("How well the best source matched, per search", loc="left", fontsize=11, color=INK)

for ax in (left, right):
    ax.tick_params(colors=MUTED, labelsize=9.5, length=0)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)

fig.suptitle("A trace shows where the time went, and how well retrieval matched",
             x=0.02, ha="left", fontsize=14, fontweight="bold", color=INK)
fig.text(0.02, 0.88, "90 traced searches, no LLM. Left: the median one; the reranker is most of it. "
         "Right: questions the documents can't answer (orange) score lower on average, but overlap.",
         fontsize=9.5, color=MUTED)
fig.subplots_adjust(left=0.14, right=0.98, top=0.77, bottom=0.12, wspace=0.42)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor="white")
print(f"Wrote {OUT}")
