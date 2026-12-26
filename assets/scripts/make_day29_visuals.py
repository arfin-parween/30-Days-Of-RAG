"""Day 29 chart: the load test, one server process with 1 to 8 clients at once.

Run from the repo root, after 29_Day_Deploying_Your_RAG_App/code/3_load_test.py:
    python assets/scripts/make_day29_visuals.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#1f2a37", "#5b6675", "#e6e9ee"
REPO = Path(__file__).resolve().parents[2]
rows = json.loads((REPO / ".cache" / "day29_load.json").read_text(encoding="utf-8"))
clients = [str(r["clients"]) for r in rows]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"wspace": 0.28})
fig.subplots_adjust(top=0.74, bottom=0.14, left=0.06, right=0.98)

for ax in (left, right):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_xlabel("clients sending requests at the same time")

bars = left.bar(clients, [r["rps"] for r in rows], width=0.55, color=BLUE)
for b, r in zip(bars, rows):
    left.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.2, f"{r['rps']}", ha="center", va="bottom", color=INK)
left.set_ylim(0, max(r["rps"] for r in rows) * 1.35)
left.set_title("Throughput: requests per second", loc="left", color=INK, fontsize=11, pad=10)

x = range(len(rows))
p50 = [r["p50_ms"] for r in rows]
p95 = [r["p95_ms"] for r in rows]
right.plot(x, p95, color=ORANGE, linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=2)
right.plot(x, p50, color=BLUE, linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=2)
right.set_xticks(list(x), clients)
right.set_ylim(0, max(p95) * 1.25)
right.text(len(rows) - 1 + 0.12, p95[-1], f"p95  {p95[-1]:.0f} ms", color=INK, va="center")
right.text(len(rows) - 1 + 0.12, p50[-1], f"p50  {p50[-1]:.0f} ms", color=INK, va="center")
right.text(0.1, p50[0] - max(p95) * 0.04, f"p50 {p50[0]:.0f} ms", color=INK, ha="left", va="top")
right.set_xlim(-0.3, len(rows) - 1 + 0.9)
right.set_title("Latency per request (ms)", loc="left", color=INK, fontsize=11, pad=10)

fig.suptitle("One process, more clients: same throughput, longer waits", x=0.02, ha="left", fontsize=14,
             fontweight="bold", color=INK, y=0.97)
fig.text(0.02, 0.86, "POST /search (retrieval and reranking, no LLM), 66 requests per level, one uvicorn process. "
         "Searches run one at a time,\nso extra clients queue. "
         "Measured on a laptop CPU: your numbers will differ.", color=MUTED, fontsize=9.5, va="center")
out = REPO / "29_Day_Deploying_Your_RAG_App" / "images" / "load_test.png"
fig.savefig(out, dpi=150)
print(f"saved {out.relative_to(REPO).as_posix()}")
