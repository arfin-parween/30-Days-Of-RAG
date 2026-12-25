"""Day 20, script 2: three ways to make images searchable, measured.

16 questions in data/eval/image_questions.jsonl, each answered only by one of the
seven images in data/images/. Ways to search them:

    alt text only         what Ask My Docs v1.11 indexed: ![alt](file.png)
    + descriptions        a description of each image goes into the document, below
                          the image. Here: the hand-written reference descriptions in
                          data/eval/image_descriptions.jsonl (what a good vision model
                          writes), or, with --llm, your vision LLM's own
    CLIP                  no text at all: CLIP embeds the question and the pixels
                          into one vector space (downloads about 600 MB the first time)

Measured two ways:
- among the 7 images: is the right image ranked first?
- in the full index (the 4 course documents + the guide, the Ask My Docs retriever):
  is the image's section #1, and is the answer anywhere in the top-3 context?

Run from the repo root:
    python 20_Day_Multimodal_RAG/code/2_image_retrieval.py
    python 20_Day_Multimodal_RAG/code/2_image_retrieval.py --llm   (also your vision LLM's descriptions)
"""

import argparse
import copy
import json

from ask_my_docs import config
from ask_my_docs.embeddings import embed, normalize
from ask_my_docs.evaluate import _norm, hit_rate, load_eval_set, run_retrieval_eval
from ask_my_docs.hybrid import HybridStore
from ask_my_docs.images import ClipIndex, describe_images, find_images, handwritten_descriptions
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import CURRENT_ONLY, attach_catalog
from ask_my_docs.parents import ParentStore
from ask_my_docs.rerank import RerankStore
from ask_my_docs.vectorstore import ChromaStore

QUESTIONS = config.EVAL_DIR / "image_questions.jsonl"


def section_of(doc, ref) -> str:
    return doc.text[:ref.start].rsplit("\n## ", 1)[1].split("\n", 1)[0].strip()


def among_images(questions, texts: dict[str, str]) -> float:
    """Rank the 7 images by the text that represents them; is the right one first?"""
    names = list(texts)
    vectors = normalize(embed([texts[n] for n in names]))
    queries = normalize(embed([q["question"] for q in questions]))
    best = (queries @ vectors.T).argmax(axis=1)
    return sum(names[b] == q["image"] for b, q in zip(best, questions)) / len(questions)


def full_index(questions, base_docs, guide, name: str):
    """Search the course documents + this version of the guide with the Ask My Docs retriever."""
    store = ParentStore(RerankStore(HybridStore(ChromaStore("children-200-contextual-of-sections", name=name))))
    store.sync(attach_catalog(base_docs + [guide]), quiet=True)
    sections = {ref.name: section_of(guide, ref) for ref in find_images(guide)}
    at1 = at3 = answer = 0
    for q in questions:
        hits = store.search(q["question"], 3, where=CURRENT_ONLY)
        right = [c.source == guide.metadata["source"] and c.title == sections[q["image"]] for c, _ in hits]
        at1 += right[0]
        at3 += any(right)
        answer += any(_norm(q["answer"]) in _norm(c.text) for c, _ in hits)
    n = len(questions)
    return store, at1 / n, at3 / n, answer / n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="also describe the images with your vision LLM")
    args = parser.parse_args()

    questions = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line]
    base_docs = load_folder(config.DATA_DIR)
    original = load_folder(config.IMAGES_DIR)[0]
    refs = find_images(original)
    print(f"{len(questions)} questions about {len(refs)} images\n")

    modes = [("alt text only (v1.11)", "alt"), ("+ descriptions (hand-written)", "handwritten")]
    if args.llm:
        modes.append((f"+ descriptions ({config.LLM_MODEL})", "llm"))
    written = handwritten_descriptions()

    print(f"{'search with':<34}{'among 7 images':>16}{'full index':>12}{'full index':>12}{'answer in':>12}")
    print(f"{'':<34}{'right #1':>16}{'right #1':>12}{'right top 3':>12}{'context':>12}")
    saved, described_store = {}, None
    for label, mode in modes:
        guide = describe_images(copy.deepcopy(original), mode)
        if mode == "alt":
            texts = {r.name: r.alt for r in refs}
        else:
            # the text each image is indexed with: its alt text + its description
            texts = {r.name: r.alt + " " + (written.get(r.name, "") if mode == "handwritten"
                                             else guide.text.split(f"({r.name}): ", 1)[1].split("\n", 1)[0])
                     for r in refs}
        among = among_images(questions, texts)
        store, at1, at3, answer = full_index(questions, base_docs, guide, f"data-images-{mode}")
        if mode == "handwritten":
            described_store = store
        print(f"{label:<34}{among:>16.0%}{at1:>12.0%}{at3:>12.0%}{answer:>12.0%}")
        saved[label] = {"among": among, "at1": at1, "at3": at3, "answer": answer}

    clip = ClipIndex([r.path for r in refs])
    right = sum(clip.search(q["question"], 1)[0][0].name == q["image"] for q in questions) / len(questions)
    print(f"{'CLIP (question vs pixels)':<34}{right:>16.0%}{'-':>12}{'-':>12}{'-':>12}")
    saved["CLIP (question vs pixels)"] = {"among": right}

    print("\nCLIP, question by question (the image it ranked first):")
    for q in questions:
        (path, score), = clip.search(q["question"], 1)
        mark = "✅" if path.name == q["image"] else "❌"
        print(f"   {mark} {score:.3f}  {path.name:<24} {q['question']}")

    # Adding descriptions must not hurt the questions about the other documents
    results = run_retrieval_eval(load_eval_set(base_docs), described_store, where=CURRENT_ONLY)
    print(f"\nWith the described guide in the index, the Week 1 eval set still gets "
          f"hit@1 {hit_rate(results, 1):.0%} · hit@3 {hit_rate(results, 3):.0%}")
    out = config.CACHE_DIR / "day20_images.json"
    out.write_text(json.dumps(saved, indent=1), encoding="utf-8")
    print(f"Saved to {out.relative_to(config.REPO_ROOT)}")


if __name__ == "__main__":
    main()
