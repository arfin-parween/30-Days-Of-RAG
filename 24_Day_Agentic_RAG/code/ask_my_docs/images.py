"""Images: make the pictures in documents searchable and answerable (Day 20).

A loader reads text. An image in a document reaches the index as, at best, its
alt text: "![Org chart of the engineering department](org_chart.png)". Who leads
the payments team is in the pixels, and the pixels are thrown away.

Two ways to fix that:

    describe   turn every image into text when loading: a vision LLM writes a
               description (with all the text it can read in the image), and the
               description goes into the document right below the image. Search,
               chunking, parents and the prompt then work unchanged.
    embed      put images and questions in one vector space with a multimodal
               embedding model (CLIP), and search the pixels directly.

And at answer time, a vision LLM can be sent the image itself (pipeline.answer(vision=True)).
"""

import base64
import hashlib
import json
import mimetypes
import re
from dataclasses import dataclass
from pathlib import Path

from . import config
from .loaders import Document

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
IMAGE_REF = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)\)")
DESCRIPTIONS = config.EVAL_DIR / "image_descriptions.jsonl"  # written by hand for the course images
DESCRIPTION_CACHE = config.CACHE_DIR / "descriptions"
MODES = ("alt", "handwritten", "llm")

# Where each image referenced by a loaded document lives: (document source, file name) -> path.
IMAGE_PATHS: dict[tuple[str, str], Path] = {}


@dataclass
class ImageRef:
    alt: str
    name: str        # as written in the document, e.g. "org_chart.png"
    path: Path       # the file on disk
    start: int       # where the reference ends in the document text
    end: int


def find_images(doc: Document) -> list[ImageRef]:
    """Every Markdown image reference ![alt](file) in a document whose file exists."""
    folder = Path(doc.metadata.get("folder", "."))
    refs = []
    for m in IMAGE_REF.finditer(doc.text):
        path = (folder / m.group(2)).resolve()
        if path.suffix.lower() in IMAGE_TYPES and path.exists():
            refs.append(ImageRef(m.group(1), m.group(2), path, m.start(), m.end()))
    return refs


def data_url(path: Path) -> str:
    """An image as a data: URL, the way OpenAI-compatible APIs accept images."""
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


# -------------------------------------------------------------------- descriptions

DESCRIBE_PROMPT = """You describe images from company documents so that they can be found by search
and used to answer questions, without anyone seeing the image.

Write one paragraph:
1. Start with what kind of image it is (diagram, chart, screenshot, scanned page, photo, table...) and its title.
2. Copy ALL readable text exactly: labels, numbers, names, dates, headings, button texts.
3. Explain the structure: what is connected to what, what is next to what, which value belongs to which label.
4. Mention anything highlighted (colour, arrows, ticks).
Do not guess what you can't read. Do not add facts that aren't in the image."""


def handwritten_descriptions() -> dict[str, str]:
    """The course's reference descriptions: what a good vision model should write."""
    if not DESCRIPTIONS.exists():
        return {}
    lines = DESCRIPTIONS.read_text(encoding="utf-8").splitlines()
    return {row["image"]: row["description"] for row in map(json.loads, filter(None, lines))}


def describe_with_llm(path: Path) -> str:
    """Ask the vision LLM for a description, cached by the image's content."""
    from .llm import ask_with_usage  # needs an LLM; the rest of this module doesn't

    key = hashlib.sha256(path.read_bytes() + DESCRIBE_PROMPT.encode()).hexdigest()[:24]
    cached = DESCRIPTION_CACHE / f"{key}.txt"
    if cached.exists():
        return cached.read_text(encoding="utf-8")
    reply, _ = ask_with_usage("Describe this image.", system=DESCRIBE_PROMPT, images=[path])
    text = " ".join(reply.split())
    DESCRIPTION_CACHE.mkdir(parents=True, exist_ok=True)
    cached.write_text(text, encoding="utf-8")
    return text


def describe_images(doc: Document, mode: str = "handwritten") -> Document:
    """Put a description of every image into the document text, right below the image.

    mode: "alt"          leave the alt text only (what Ask My Docs did until v1.11)
          "handwritten"  the course's reference descriptions; other images keep their alt text
          "llm"          ask your vision LLM (cached in .cache/descriptions/)
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {', '.join(MODES)}")
    refs = find_images(doc)
    for ref in refs:
        IMAGE_PATHS[(doc.metadata["source"], ref.name)] = ref.path
    if mode == "alt" or not refs:
        return doc
    written = handwritten_descriptions() if mode == "handwritten" else {}
    text, offset = doc.text, 0
    for ref in refs:
        description = written.get(ref.name) if mode == "handwritten" else describe_with_llm(ref.path)
        if not description:
            continue
        insert = f"\n\n> Image description ({ref.name}): {description}"
        position = ref.end + offset
        text = text[:position] + insert + text[position:]
        offset += len(insert)
    doc.text = text
    doc.metadata["images"] = len(refs)
    return doc


def images_in(chunk) -> list[Path]:
    """The image files a chunk refers to (for sending them to a vision LLM)."""
    found = []
    for m in IMAGE_REF.finditer(chunk.text):
        path = IMAGE_PATHS.get((chunk.source, m.group(2)))
        if path and path not in found:
            found.append(path)
    return found


# --------------------------------------------------- multimodal embeddings (CLIP)

CLIP_TEXT = "Qdrant/clip-ViT-B-32-text"
CLIP_VISION = "Qdrant/clip-ViT-B-32-vision"


class ClipIndex:
    """Search images by their pixels: CLIP embeds images and text into the same space.

    Downloads two models the first time (about 600 MB together).
    """

    def __init__(self, paths: list[Path]):
        import numpy as np
        from fastembed import ImageEmbedding, TextEmbedding

        self.np, self.paths = np, list(paths)
        self.text_model = TextEmbedding(CLIP_TEXT)
        vectors = np.array(list(ImageEmbedding(CLIP_VISION).embed([str(p) for p in self.paths])))
        self.vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def search(self, question: str, k: int = 3) -> list[tuple[Path, float]]:
        query = self.np.array(list(self.text_model.embed([question])))[0]
        scores = self.vectors @ (query / self.np.linalg.norm(query))
        order = self.np.argsort(-scores)[:k]
        return [(self.paths[i], float(scores[i])) for i in order]
