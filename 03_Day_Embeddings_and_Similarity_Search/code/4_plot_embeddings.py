"""Step 4: see the meaning space.

Embeddings have hundreds of dimensions. We squash them down to 2 with PCA
(principal component analysis) so we can plot them. Sentences about the same
topic should land near each other, and the question should land near its answer.

Saves: my_embedding_map.png next to this script.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from embeddings import EMBED_MODEL, embed

TOPICS = {
    "Pets": [
        "Dogs are welcome in the office",
        "Cats are not allowed",
        "Each dog must be registered",
        "Puppies need a calm space",
        "Pet food is kept in the kitchen",
    ],
    "Money": [
        "The learning budget is 1,150 euros",
        "Submit expenses within 47 days",
        "Meals are covered up to 55 euros",
        "Taxis are paid at night only",
        "Unused budget does not roll over",
    ],
    "Laptops & security": [
        "Laptops are replaced every 3.5 years",
        "Passwords need 16 characters",
        "Report a stolen laptop within 24 hours",
        "Complete the security training",
        "Never paste customer data into AI tools",
    ],
}
QUESTION = "Can I bring my kitten?"
COLORS = {"Pets": "#257de0", "Money": "#f47230", "Laptops & security": "#00b894"}


def fit_pca_2d(vectors: np.ndarray):
    """Find the 2 directions of greatest spread. Returns a function that projects onto them."""
    mean = vectors.mean(axis=0)
    _, _, vt = np.linalg.svd(vectors - mean, full_matrices=False)
    return lambda v: (v - mean) @ vt[:2].T


def main() -> None:
    labels, texts = [], []
    for topic, sentences in TOPICS.items():
        labels += [topic] * len(sentences)
        texts += sentences
    vectors = embed(texts + [QUESTION])
    project = fit_pca_2d(vectors[:-1])  # fit on the sentences, then place the question
    points = project(vectors)

    fig, ax = plt.subplots(figsize=(9, 6), dpi=120)
    for topic, color in COLORS.items():
        idx = [i for i, label in enumerate(labels) if label == topic]
        ax.scatter(points[idx, 0], points[idx, 1], s=70, color=color, label=topic,
                   edgecolor="white", linewidth=2, zorder=3)
        for i in idx:
            ax.annotate(texts[i], points[i], textcoords="offset points", xytext=(8, 4),
                        fontsize=8, color="#666666")

    q = points[-1]
    ax.scatter(*q, marker="*", s=320, color="#191919", zorder=4, label="Question")
    ax.annotate(QUESTION, q, textcoords="offset points", xytext=(10, -14),
                fontsize=9, fontweight="bold", color="#191919")

    ax.set_title(f"Sentences in meaning space ({EMBED_MODEL})\n"
                 f"{vectors.shape[1]} dimensions squashed to 2 with PCA, so distances are approximate",
                 loc="left", fontsize=10, color="#191919")
    ax.set_xticks([]), ax.set_yticks([])
    ax.margins(x=0.35, y=0.12)  # room for the labels
    for spine in ax.spines.values():
        spine.set_color("#e7e7e7")
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()

    out = Path(__file__).with_name("my_embedding_map.png")
    fig.savefig(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
