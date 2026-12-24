"""Generate the Day 6 visuals from real chunkers and real eval results.

1. chunk_boundaries.svg: where each chunker cuts the engineering guide
2. chunker_scorecard.png: hit@1 and hit@3 for every chunker

Run from the repo root (uses the default local embedding model):
    python assets/scripts/make_day06_visuals.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "06_Day_Chunking_and_Evaluation" / "code"))
import embeddings  # noqa: E402
from chunkers import CHUNKERS, _section_spans, chunk_all  # noqa: E402
from evaluate import hit_rate, load_eval_set, run_eval  # noqa: E402
from index import build_index  # noqa: E402
from loaders import load_folder, load_text  # noqa: E402

IMAGES = ROOT / "06_Day_Chunking_and_Evaluation" / "images"
BLUE, BLUE_LIGHT, ORANGE, INK, MUTED, GRID = "#257de0", "#8dbdf0", "#f47230", "#1f2a37", "#5b6675", "#e6e9ee"


# ---------------------------------------------------------- 1. boundaries SVG


def chunk_spans(doc, chunks):
    """Find each chunk's (start, end) in the document text."""
    spans, cursor = [], 0
    for chunk in chunks:
        text = chunk.text
        pos = doc.text.find(text, max(0, cursor - 400))
        if pos < 0:  # a section-capped piece starts with a copied heading
            text = text.split("\n", 1)[1]
            pos = doc.text.find(text, max(0, cursor - 400))
        spans.append((pos, pos + len(text)))
        cursor = pos + len(text)
    return spans


def model_reads_until(text: str) -> int:
    """Character offset where the embedding model stops reading (512 tokens)."""
    embeddings.embed(["warm-up"])
    encoding = embeddings._local_model.model.tokenizer.encode(text)
    return max(end for _, end in encoding.offsets)


def boundaries_svg() -> str:
    doc = load_text(ROOT / "data" / "zentrova_engineering_guide.md")
    n = len(doc.text)
    x0, width = 210, 760
    sx = lambda pos: x0 + pos / n * width  # noqa: E731

    rows = [
        ("sections", "one chunk per section"),
        ("sections-capped-1000", "long sections split"),
        ("recursive-500", "natural boundaries"),
        ("fixed-300", "cut every 300 chars"),
        ("fixed-300-overlap-75", "…with 75 chars overlap"),
    ]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 470" width="1000" height="470" '
        "font-family=\"-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif\">",
        "<title>Where five chunkers cut the Zentrova engineering guide</title>",
        '<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        f'<rect width="6" height="6" fill="#fde2d6"/><line x1="0" y1="0" x2="0" y2="6" stroke="{ORANGE}" stroke-width="2"/>'
        "</pattern></defs>",
        '<rect width="1000" height="470" fill="#ffffff"/>',
        f'<text x="30" y="38" font-size="20" font-weight="700" fill="{INK}">Same document, five chunkers</text>',
        f'<text x="30" y="61" font-size="13.5" fill="{MUTED}">zentrova_engineering_guide.md, drawn to scale. '
        "Each box is one chunk; each chunk becomes one vector.</text>",
    ]

    # Section bands
    y_sec = 86
    for i, (title, a, b) in enumerate(_section_spans(doc)):
        fill = "#f3f5f8" if i % 2 == 0 else "#e8ecf1"
        out.append(f'<rect x="{sx(a):.1f}" y="{y_sec}" width="{sx(b) - sx(a):.1f}" height="320" fill="{fill}"/>')
        label = {"Development Environment": "Dev env", "Introduction": "Intro"}.get(title, title)
        out.append(
            f'<text x="{(sx(a) + sx(b)) / 2:.1f}" y="{y_sec + 18}" font-size="12" font-weight="600" '
            f'fill="{MUTED}" text-anchor="middle">{label}</text>'
        )

    y = 124
    for name, desc in rows:
        chunks = CHUNKERS[name](doc)
        spans = chunk_spans(doc, chunks)
        out.append(f'<text x="30" y="{y + 15}" font-size="14" font-weight="700" fill="{INK}">{name}</text>')
        out.append(f'<text x="30" y="{y + 33}" font-size="12" fill="{MUTED}">{desc} · {len(chunks)} chunks</text>')
        overlap = "overlap" in name
        for i, (a, b) in enumerate(spans):
            lane = (i % 2) * 18 if overlap else 0
            h = 18 if overlap else 36
            color = BLUE if i % 2 == 0 else BLUE_LIGHT
            x1, x2 = sx(a) + 1, sx(b) - 1
            out.append(f'<rect x="{x1:.1f}" y="{y + lane}" width="{max(x2 - x1, 1):.1f}" height="{h}" rx="4" fill="{color}"/>')
            if name == "sections":
                limit = a + model_reads_until(doc.text[a:b])
                if limit < b - 5:  # part of this chunk is never read
                    xl = sx(limit)
                    out.append(f'<rect x="{xl:.1f}" y="{y}" width="{x2 - xl:.1f}" height="{h}" rx="4" fill="url(#hatch)"/>')
        y += 56

    # Legend
    out += [
        f'<rect x="210" y="424" width="14" height="14" rx="3" fill="{BLUE}"/>',
        f'<rect x="226" y="424" width="14" height="14" rx="3" fill="{BLUE_LIGHT}"/>',
        f'<text x="248" y="436" font-size="12.5" fill="{INK}">chunks (two shades, so neighbours stand apart)</text>',
        '<rect x="560" y="424" width="14" height="14" rx="3" fill="url(#hatch)"/>',
        f'<text x="582" y="436" font-size="12.5" fill="{INK}">past the model\'s 512-token limit: never embedded</text>',
        "</svg>",
    ]
    return "\n".join(out)


# ---------------------------------------------------------- 2. scorecard PNG


def scorecard_png() -> None:
    documents = load_folder(ROOT / "data")
    items = load_eval_set(documents)
    names, at1, at3 = [], [], []
    for name in CHUNKERS:
        chunks = chunk_all(documents, name)
        results = run_eval(items, chunks, build_index(chunks, name=f"day06-{name}", quiet=True))
        names.append(name)
        at1.append(hit_rate(results, 1) * 100)
        at3.append(hit_rate(results, 3) * 100)
    print(dict(zip(names, zip(at1, at3))))

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ys = list(range(len(names)))[::-1]
    h = 0.36
    ax.barh([y + h / 2 + 0.02 for y in ys], at3, height=h, color=BLUE, label="hit@3: in the top 3")
    ax.barh([y - h / 2 - 0.02 for y in ys], at1, height=h, color=ORANGE, label="hit@1: ranked first")
    for y, v3, v1 in zip(ys, at3, at1):
        ax.text(v3 + 1, y + h / 2 + 0.02, f"{v3:.0f}%", va="center", fontsize=10, color=INK)
        ax.text(v1 + 1, y - h / 2 - 0.02, f"{v1:.0f}%", va="center", fontsize=10, color=INK)
    ax.set_yticks(ys, names, fontsize=11, color=INK)
    ax.set_xlim(0, 110)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(axis="x", colors=MUTED, labelsize=10)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    fig.legend(loc="upper left", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.015, 0.87))
    fig.suptitle("Retrieval scorecard: 33 questions, 4 documents", x=0.02, ha="left",
                 fontsize=14, fontweight="bold", color=INK)
    fig.text(0.02, 0.885, "Share of questions whose answer text is in the retrieved chunks "
             "(bge-small-en-v1.5)", fontsize=10, color=MUTED)
    fig.subplots_adjust(left=0.24, right=0.97, top=0.78, bottom=0.08)
    fig.savefig(IMAGES / "chunker_scorecard.png", facecolor="white")


if __name__ == "__main__":
    IMAGES.mkdir(exist_ok=True)
    (IMAGES / "chunk_boundaries.svg").write_text(boundaries_svg(), encoding="utf-8")
    scorecard_png()
    print(f"Wrote {IMAGES / 'chunk_boundaries.svg'} and {IMAGES / 'chunker_scorecard.png'}")
