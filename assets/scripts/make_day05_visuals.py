"""Generate the Day 5 token chart: how much of a real web page is content.

Downloads the Wikipedia article on RAG, so the numbers drift a little as the
page is edited. Run from the repo root:
    python assets/scripts/make_day05_visuals.py
"""

import sys
import urllib.request
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tiktoken
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "05_Day_Loading_Documents" / "code"))
from loaders import html_to_text  # noqa: E402

URL = "https://en.wikipedia.org/wiki/Retrieval-augmented_generation"
OUT = ROOT / "05_Day_Loading_Documents" / "images" / "web_page_tokens.png"

BLUE, INK, MUTED, GRID = "#257de0", "#1f2a37", "#5b6675", "#e6e9ee"

request = urllib.request.Request(URL, headers={"User-Agent": "30-days-of-rag-course/1.0"})
html = urllib.request.urlopen(request, timeout=30).read().decode("utf-8")
encoder = tiktoken.get_encoding("o200k_base")

rows = [
    ("Raw HTML", html),
    ("All text\n(get_text)", " ".join(BeautifulSoup(html, "html.parser").get_text(" ").split())),
    ("Main content\n(html_to_text)", html_to_text(html)[1]),
]
labels = [r[0] for r in rows]
tokens = [len(encoder.encode(r[1])) for r in rows]
print(dict(zip([l.replace("\n", " ") for l in labels], tokens)))

fig, ax = plt.subplots(figsize=(9, 3.4), dpi=150)
y = range(len(rows))[::-1]
ax.barh(list(y), tokens, height=0.56, color=BLUE)
for yi, t in zip(y, tokens):
    ax.text(t + max(tokens) * 0.012, yi, f"{t:,} tokens", va="center", fontsize=11, color=INK)

ax.set_yticks(list(y), labels, fontsize=11, color=INK)
ax.set_xlim(0, max(tokens) * 1.2)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
ax.tick_params(axis="x", colors=MUTED, labelsize=10)
ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color=GRID, linewidth=1)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)

ratio = tokens[0] / tokens[2]
fig.suptitle(
    f"The Wikipedia page on RAG: {ratio:.0f}× fewer tokens after cleaning",
    x=0.02, ha="left", fontsize=14, fontweight="bold", color=INK,
)
fig.text(0.02, 0.86, f"Tokens counted with tiktoken (o200k_base), page fetched {date.today():%B %Y}",
         fontsize=10, color=MUTED)
fig.subplots_adjust(left=0.2, right=0.97, top=0.78, bottom=0.12)
fig.savefig(OUT, facecolor="white")
print(f"Wrote {OUT}")
