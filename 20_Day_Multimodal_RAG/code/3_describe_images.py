"""Day 20, script 3: describing images with a vision LLM, and checking the descriptions.

A description is only useful if it contains the facts people will ask about. For
each image, this script checks which of the answers in data/eval/image_questions.jsonl
appear in its description:

- without --llm: the hand-written reference descriptions (16/16 by construction:
  they show what a good description looks like)
- with --llm: your vision LLM's descriptions, written with DESCRIBE_PROMPT from
  ask_my_docs/images.py and cached in .cache/descriptions/

Run from the repo root:
    python 20_Day_Multimodal_RAG/code/3_describe_images.py
    python 20_Day_Multimodal_RAG/code/3_describe_images.py --llm      (needs a vision model)
"""

import argparse
import json
import time

from ask_my_docs import config
from ask_my_docs.evaluate import _norm
from ask_my_docs.images import DESCRIBE_PROMPT, describe_with_llm, find_images, handwritten_descriptions
from ask_my_docs.loaders import load_folder

QUESTIONS = config.EVAL_DIR / "image_questions.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="describe the images with your vision LLM")
    args = parser.parse_args()

    questions = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line]
    refs = find_images(load_folder(config.IMAGES_DIR)[0])
    written = handwritten_descriptions()
    who = config.LLM_MODEL if args.llm else "hand-written reference"
    if args.llm:
        print(f"The prompt (system message), sent with each image:\n\n{DESCRIBE_PROMPT}\n")
    print(f"Descriptions: {who}\n")

    covered = total = 0
    for ref in refs:
        t0 = time.perf_counter()
        description = describe_with_llm(ref.path) if args.llm else written[ref.name]
        seconds = time.perf_counter() - t0
        asked = [q for q in questions if q["image"] == ref.name]
        found = [q for q in asked if _norm(q["answer"]) in _norm(description)]
        covered += len(found)
        total += len(asked)
        timing = f" · {seconds:.1f} s" if args.llm else ""
        print(f"🖼️  {ref.name}: {len(found)}/{len(asked)} facts{timing}")
        print(f"   {description[:160]}{'…' if len(description) > 160 else ''}")
        for q in asked:
            mark = "✅" if q in found else "❌"
            print(f"   {mark} \"{q['answer']}\"  ({q['question']})")
        print()
    print(f"{covered}/{total} facts the questions need are in the descriptions")


if __name__ == "__main__":
    main()
