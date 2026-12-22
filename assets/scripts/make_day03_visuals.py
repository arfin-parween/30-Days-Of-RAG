"""Regenerate the Day 3 images from real embeddings.

Outputs (in 03_Day_Embeddings_and_Similarity_Search/images/):
  embedding_map.png    static map of sentences in meaning space
  semantic_search.gif  animation: a question lands in the map and finds its top 3

Run from the repo root:  python assets/scripts/make_day03_visuals.py
Needs: pip install -r requirements.txt pillow
"""

import importlib.util
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

REPO = Path(__file__).resolve().parents[2]
DAY3 = REPO / "03_Day_Embeddings_and_Similarity_Search"
sys.path.insert(0, str(DAY3 / "code"))

from embeddings import cosine_similarity, embed  # noqa: E402

spec = importlib.util.spec_from_file_location("plot", DAY3 / "code" / "4_plot_embeddings.py")
plot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot)

OUT = DAY3 / "images"
OUT.mkdir(exist_ok=True)

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def make_static_map() -> None:
    plot.main()
    shutil.copy(DAY3 / "code" / "my_embedding_map.png", OUT / "embedding_map.png")


def make_gif() -> None:
    labels, texts = [], []
    for topic, sentences in plot.TOPICS.items():
        labels += [topic] * len(sentences)
        texts += sentences
    vectors = embed(texts + [plot.QUESTION])
    project = plot.fit_pca_2d(vectors[:-1])
    pts = project(vectors)
    q = pts[-1]

    scores = [cosine_similarity(vectors[-1], v) for v in vectors[:-1]]
    top3 = list(np.argsort(scores)[::-1][:3])

    fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.91, bottom=0.03)

    n_fade, n_drop, n_lines, n_hold = 10, 8, 24, 30
    total = n_fade + n_drop + n_lines + n_hold

    def draw(frame: int) -> None:
        ax.clear()
        ax.set_xticks([]), ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(GRID)
        ax.set_xlim(pts[:, 0].min() - 0.45, pts[:, 0].max() + 0.25)
        ax.set_ylim(pts[:, 1].min() - 0.06, pts[:, 1].max() + 0.06)

        alpha = min(1.0, (frame + 1) / n_fade)
        for topic, color in plot.COLORS.items():
            idx = [i for i, label in enumerate(labels) if label == topic]
            ax.scatter(pts[idx, 0], pts[idx, 1], s=60, color=color, alpha=alpha,
                       edgecolor="white", linewidth=2, zorder=3, label=topic)
        ax.legend(frameon=False, loc="lower left", fontsize=9)

        step = "1. Your documents, embedded"
        if frame >= n_fade:
            t = min(1.0, (frame - n_fade + 1) / n_drop)
            ax.scatter(q[0], q[1] + (1 - t) * 0.25, marker="*", s=300, color=INK, zorder=5)
            ax.annotate(plot.QUESTION, (q[0], q[1] + (1 - t) * 0.25), textcoords="offset points",
                        xytext=(10, -14), fontsize=10, fontweight="bold", color=INK)
            step = "2. Embed the question"

        if frame >= n_fade + n_drop:
            t = min(1.0, (frame - n_fade - n_drop + 1) / n_lines)
            for rank, i in enumerate(top3):
                local = np.clip(t * 3 - rank, 0, 1)  # draw the lines one after another
                if local <= 0:
                    continue
                end = q + (pts[i] - q) * local
                ax.plot([q[0], end[0]], [q[1], end[1]], color=INK, linewidth=2, zorder=4)
                if local >= 1:
                    # Label on the side away from the question, so it never sits on a line.
                    left = pts[i][0] < q[0]
                    ax.annotate(f"#{rank + 1}  {texts[i]}  ({scores[i]:.2f})", pts[i],
                                textcoords="offset points", xytext=(-10 if left else 10, 0),
                                ha="right" if left else "left", va="center",
                                fontsize=9, color=INK)
            step = "3. Find the nearest chunks (cosine similarity)"

        if frame >= n_fade + n_drop + n_lines:
            step = "4. Send the top 3 to the LLM as context"

        ax.set_title(f"Semantic search  ·  {step}", loc="left", fontsize=11, color=INK)

    anim = FuncAnimation(fig, draw, frames=total)
    anim.save(OUT / "semantic_search.gif", writer=PillowWriter(fps=10))
    print(f"Saved {OUT / 'semantic_search.gif'}")


if __name__ == "__main__":
    make_static_map()
    make_gif()
