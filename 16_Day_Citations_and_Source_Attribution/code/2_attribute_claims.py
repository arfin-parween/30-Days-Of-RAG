"""Post-hoc attribution: given a sentence, find the part of the documents it comes from.

data/eval/claims.jsonl has 24 claims that paraphrase a fact from one section
of the Zentrova documents, and 8 that are not supported (wrong numbers, a
contradiction, and facts that aren't in any document).

Four ways to attribute a claim, against all sections of the current documents:

    BM25 over sections           keyword overlap (Day 10)
    vectors over sections        embedding similarity (Day 3)
    vectors over sentences       the same, one sentence at a time
    vectors -> reranker          top 20 sentences by vector, reordered by the cross-encoder (Day 11)

Run:  python 2_attribute_claims.py

No LLM needed.
"""

import json
import statistics
import time

import numpy as np

from ask_my_docs import config
from ask_my_docs.bm25 import BM25
from ask_my_docs.chunkers import CHUNKERS
from ask_my_docs.citations import split_sentences
from ask_my_docs.embeddings import embed, normalize
from ask_my_docs.grounding import numbers
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import attach_catalog
from ask_my_docs.rerank import cross_encoder, rerank_scores

CANDIDATES = 20

documents = [d for d in attach_catalog(load_folder(config.DATA_DIR)) if d.metadata["status"] != "archived"]
sections = [s for d in documents for s in CHUNKERS["sections"](d)]
sentences = [(i, s) for i, section in enumerate(sections) for s in split_sentences(section.text)]
claims = [json.loads(line) for line in (config.EVAL_DIR / "claims.jsonl").read_text(encoding="utf-8").splitlines()
          if line.strip()]
supported = [c for c in claims if c["supported"]]

section_vectors = normalize(embed([s.text for s in sections]))
sentence_vectors = normalize(embed([s for _, s in sentences]))
bm25 = BM25(sections)
cross_encoder()  # load it before timing anything


def by_bm25(claim):
    return int(np.argmax(bm25.score(claim))), None


def by_vector_sections(claim):
    return int(np.argmax(section_vectors @ normalize(embed([claim]))[0])), None


def by_vector_sentences(claim):
    best = int(np.argmax(sentence_vectors @ normalize(embed([claim]))[0]))
    return sentences[best][0], sentences[best][1]


def by_reranker(claim):
    sims = sentence_vectors @ normalize(embed([claim]))[0]
    top = np.argsort(-sims)[:CANDIDATES]
    scores = rerank_scores(claim, [sentences[i][1] for i in top])
    best = int(top[int(np.argmax(scores))])
    return sentences[best][0], sentences[best][1], max(scores)


methods = {
    "BM25 over sections": by_bm25,
    "vectors over sections": by_vector_sections,
    "vectors over sentences": by_vector_sentences,
    f"vectors -> reranker (top {CANDIDATES})": by_reranker,
}


def is_right(section, claim):
    return section.source == claim["source"] and section.title == claim["section"]


print(f"\nWhich section does each claim come from? {len(supported)} paraphrased claims, "
      f"{len(sections)} sections, {len(sentences)} sentences\n")
print(f"{'method':<34}{'right section':>14}{'ms/claim':>10}")
misses = {}
for name, method in methods.items():
    right, times, wrong = 0, [], []
    for claim in supported:
        start = time.perf_counter()
        section = sections[method(claim["claim"])[0]]
        times.append((time.perf_counter() - start) * 1000)
        if is_right(section, claim):
            right += 1
        else:
            wrong.append((claim["claim"], f"{section.source} › {section.title}"))
    misses[name] = wrong
    print(f"{name:<34}{right:>7}/{len(supported)} {right / len(supported):>4.0%}{statistics.median(times):>10.0f}")

print("\nMisses of vectors -> reranker:" if misses[list(methods)[-1]] else "")
for claim, got in misses[list(methods)[-1]]:
    print(f'   "{claim}"  ->  {got}')

print("\nCan the reranker's score, or a number check, spot claims the documents don't support?\n")
print(f"{'supported':<10}{'score':>6}  {'numbers':<9} claim  ->  best supporting sentence")
rows = []
for claim in claims:
    section_i, sentence, score = by_reranker(claim["claim"])
    missing = numbers(claim["claim"]) - numbers(sentence)
    rows.append((claim["supported"], score))
    if not claim["supported"] or score < 0:
        mark = "yes" if claim["supported"] else "NO"
        print(f"{mark:<10}{score:>6.2f}  {'MISSING' if missing else 'ok':<9} \"{claim['claim']}\"")
        print(f"{'':<18}->  \"{sentence[:95]}{'…' if len(sentence) > 95 else ''}\"")
good = [s for ok, s in rows if ok]
bad = [s for ok, s in rows if not ok]
print(f"\nreranker score of the best sentence: supported claims {min(good):.2f} to {max(good):.2f}, "
      f"unsupported {min(bad):.2f} to {max(bad):.2f}")
print("(supported claims scoring above 0 are not listed)")
