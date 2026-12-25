"""Day 20, script 1: what a text pipeline sees of an image.

Loads the course documents plus data/images/zentrova_visual_guide.md, a guide whose
facts are almost all in its seven images, the way Ask My Docs v1.11 did: an image
is just its Markdown reference, ![alt text](file.png). For one question per image,
shows whether retrieval finds the right section, and whether the answer is anywhere
in the context the LLM would get.

Run from the repo root:
    python 20_Day_Multimodal_RAG/code/1_images_are_invisible.py
"""

import json

from ask_my_docs import config
from ask_my_docs.evaluate import _norm
from ask_my_docs.hybrid import HybridStore
from ask_my_docs.images import find_images
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import CURRENT_ONLY, attach_catalog
from ask_my_docs.parents import ParentStore
from ask_my_docs.rerank import RerankStore
from ask_my_docs.vectorstore import ChromaStore

QUESTIONS = config.EVAL_DIR / "image_questions.jsonl"


def section_of(doc, ref) -> str:
    """The "## " heading above an image reference."""
    return doc.text[:ref.start].rsplit("\n## ", 1)[1].split("\n", 1)[0].strip()


def main() -> None:
    guide = load_folder(config.IMAGES_DIR)[0]
    documents = attach_catalog(load_folder(config.DATA_DIR) + [guide])
    store = ParentStore(RerankStore(HybridStore(ChromaStore("children-200-contextual-of-sections",
                                                            name="data-images-alt"))))
    store.sync(documents, quiet=True)
    questions = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line]
    first = {}
    for q in questions:
        first.setdefault(q["image"], q)

    for ref in find_images(guide):
        q = first[ref.name]
        hits = store.search(q["question"], 3, where=CURRENT_ONLY)
        top = hits[0][0]
        found = top.source == guide.metadata["source"] and top.title == section_of(guide, ref)
        in_context = any(_norm(q["answer"]) in _norm(chunk.text) for chunk, _ in hits)
        print(f"\n🖼️  {ref.name} ({ref.path.stat().st_size // 1024} KB)")
        print(f"   the index sees:  ![{ref.alt}]({ref.name})")
        print(f"   ❓ {q['question']}")
        print(f"   #1: {top.label():<52} {'✅' if found else '❌'}")
        print(f"   answer \"{q['answer']}\" in the context: {'✅' if in_context else '❌'}")


if __name__ == "__main__":
    main()
