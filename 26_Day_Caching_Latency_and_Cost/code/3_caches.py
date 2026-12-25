"""Day 26, script 3: an exact cache and a semantic cache, measured for speed and for mistakes.

1. Exact cache (CachedIndex): the same question twice is searched once. "The same" means
   equal after normalization (case, spaces, punctuation). The key also holds k, the filter
   and a fingerprint of the documents, so editing a document makes every old entry unreachable.

2. Semantic cache (SemanticCache): reuse the answer of an earlier question when the new
   one's embedding is similar enough. To measure it without an LLM we use questions whose
   answers we know: a reuse is correct when both questions have the same evidence.
   - paraphrases: the 12 messy questions come with a rewrite and 3 variants each (48 in all),
     and the 32 messages of the conversations have standalone versions
   - near misses: each of the 61 questions against the other 60, which mostly have
     different answers ("Can I deploy on a Friday?" against "What's the latest time I can deploy?")

Run from the repo root:
    python 26_Day_Caching_Latency_and_Cost/code/3_caches.py
"""

import json
import statistics
import time

import numpy as np

from ask_my_docs import config
from ask_my_docs.cache import CachedIndex, cache_key, fingerprint, normalize_question
from ask_my_docs.embeddings import embed, normalize
from ask_my_docs.evaluate import _read_jsonl
from ask_my_docs.loaders import Document
from ask_my_docs.metadata import CURRENT_ONLY
from ask_my_docs.scorecard import V2, build_index, load_documents

SETS = ("ask_my_docs_eval", "exact_terms", "messy_questions")
THRESHOLDS = [0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96]
RESULTS = config.CACHE_DIR / "day26_semantic.json"  # for the chart


def same_answer(a: dict, b: dict) -> bool:
    """Same document, and one evidence string contains the other: the same fact."""
    ea, eb = a["evidence"].lower(), b["evidence"].lower()
    return a["source"] == b["source"] and (ea in eb or eb in ea)


def exact_cache(index, documents, items) -> None:
    cached = CachedIndex(index, documents)
    print("\n1. Exact cache in front of search()\n")
    rounds = [("the 61 questions", [i["question"] for i in items]),
              ("the same 61 again", [i["question"] for i in items]),
              ("lowercase, no punctuation", [i["question"].lower().rstrip("?!. ") for i in items])]
    for name, questions in rounds:
        before, times = cached.cache.hits, []
        for question in questions:
            start = time.perf_counter()
            cached.search(question, where=CURRENT_ONLY)
            times.append(time.perf_counter() - start)
        hits = cached.cache.hits - before
        print(f"   {name:<28} {hits:>2}/{len(questions)} hits   median {statistics.median(times) * 1000:>8.3f} ms")
    print(f"   normalized: {items[0]['question']!r} → {normalize_question(items[0]['question'])!r}")

    edited = [Document(d.text.replace("27 days of paid annual leave", "28 days of paid annual leave"), d.metadata)
              for d in documents]
    old, new = cached.version, fingerprint(edited)
    key_old = cache_key(normalize_question(items[0]["question"]), 3, CURRENT_ONLY, old)
    key_new = cache_key(normalize_question(items[0]["question"]), 3, CURRENT_ONLY, new)
    print(f"\n   edit the handbook (27 → 28 days of leave): fingerprint {old} → {new}")
    print(f"   the vacation question's cache key changes: {key_old[:12]}… → {key_new[:12]}…, "
          "so the old answer can't be served")


def semantic_cache(items) -> None:
    conversations = [c | {"question": c["standalone"]} for c in _read_jsonl(config.EVAL_DIR / "conversations.jsonl")]
    paraphrases = [{"question": p, "source": m["source"], "evidence": m["evidence"]}
                   for m in items if "variants" in m for p in [m["rewrite"], *m["variants"]]]
    paraphrases += [c for c in conversations if c["question"] not in {i["question"] for i in items}]

    cached_vectors = normalize(embed([i["question"] for i in items]))
    para_vectors = normalize(embed([p["question"] for p in paraphrases]))
    para_sims = para_vectors @ cached_vectors.T
    self_sims = cached_vectors @ cached_vectors.T
    np.fill_diagonal(self_sims, -1)  # a question doesn't match itself

    print(f"\n2. Semantic cache: the 61 questions are cached; who would get one of their answers?\n")
    print(f"   {len(paraphrases)} paraphrases (should reuse)          61 questions vs the other 60 (mostly different answers)")
    print(f"   {'threshold':<11}{'correct':>9}{'wrong':>8}{'miss':>7}         {'reused, right':>14}{'reused, WRONG':>15}")
    rows = []
    for t in THRESHOLDS:
        correct = wrong = 0
        for p, sims in zip(paraphrases, para_sims):
            best = int(np.argmax(sims))
            if sims[best] >= t:
                correct += same_answer(p, items[best])
                wrong += not same_answer(p, items[best])
        loo_right = loo_wrong = 0
        for i, sims in enumerate(self_sims):
            best = int(np.argmax(sims))
            if sims[best] >= t:
                loo_right += same_answer(items[i], items[best])
                loo_wrong += not same_answer(items[i], items[best])
        miss = len(paraphrases) - correct - wrong
        print(f"   {t:<11.2f}{correct:>9}{wrong:>8}{miss:>7}         {loo_right:>14}{loo_wrong:>15}")
        rows.append({"threshold": t, "correct": correct, "wrong": wrong, "miss": miss, "loo_wrong": loo_wrong})

    print("\n   The most similar pairs with DIFFERENT answers (what a low threshold would confuse):")
    pairs = sorted(((self_sims[i, j], i, j) for i in range(len(items)) for j in range(i + 1, len(items))
                    if not same_answer(items[i], items[j])), reverse=True)[:5]
    for sim, i, j in pairs:
        print(f"   {sim:.3f}  {items[i]['question']!r}  vs  {items[j]['question']!r}")
    print("\n   The least similar paraphrases with the SAME answer (what a high threshold would miss):")
    worst = sorted((float(sims[int(np.argmax(sims))]), p["question"], items[int(np.argmax(sims))]["question"])
                   for p, sims in zip(paraphrases, para_sims) if same_answer(p, items[int(np.argmax(sims))]))[:3]
    for sim, asked, matched in worst:
        print(f"   {sim:.3f}  {asked!r}  →  {matched!r}")

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(rows, indent=1), encoding="utf-8")


def main() -> None:
    documents = load_documents(V2)
    index = build_index(V2, documents)
    items = [i for f in SETS for i in _read_jsonl(config.EVAL_DIR / f"{f}.jsonl")]
    exact_cache(index, documents, items)
    semantic_cache(items)


if __name__ == "__main__":
    main()
