"""Day 26, script 2: the reranker is most of the search time. How many candidates does it need?

The cross-encoder (Day 11) reads every candidate together with the question, so its time
grows with the number of candidates: 20 until v2.4, 10 since (config.RERANK_CANDIDATES). Fewer
candidates are faster, but the right chunk may not be among them. This sweep measures
both on the 61 questions of Weeks 1-2: quality (hit@1, hit@3) and the reranker's time.

Run from the repo root:
    python 26_Day_Caching_Latency_and_Cost/code/2_rerank_candidates.py
"""

import json
import statistics
import time

from ask_my_docs import config
from ask_my_docs.cache import stage_timer
from ask_my_docs.evaluate import is_hit, load_eval_set
from ask_my_docs.hybrid import CANDIDATES
from ask_my_docs.scorecard import (V2, build_index, cell, check_conversations, check_images, check_tables,
                                   load_documents, search)

SETS = ("ask_my_docs_eval", "exact_terms", "messy_questions")
RESULTS = config.CACHE_DIR / "day26_rerank.json"  # for the chart


def main() -> None:
    documents = load_documents(V2)
    index = build_index(V2, documents)       # ParentStore(RerankStore(HybridStore(ChromaStore)))
    reranker, first_stage = index.base, index.base.first_stage
    items = [i for f in SETS for i in load_eval_set(documents, config.EVAL_DIR / f"{f}.jsonl")]
    search(index, items[0]["question"])      # warm up

    print(f"\n{'reranker candidates':<22}{'hit@1':>8}{'hit@3':>8}{'rerank ms':>12}{'search ms':>12}   (medians)")
    rows = []
    for candidates in [None, 5, 10, 20, 30, 40]:
        reranker.enabled = candidates is not None
        reranker.candidates = candidates or config.RERANK_CANDIDATES
        first_stage.candidates = max(CANDIDATES, candidates or 0)  # each retriever must offer enough
        ranks, rerank_times, totals = [], [], []
        for item in items:
            with stage_timer() as timings:
                start = time.perf_counter()
                hits = search(index, item["question"])
                totals.append(time.perf_counter() - start)
            rerank_times.append(timings.get("rerank", 0.0))
            ranks.append(next((r for r, (c, _) in enumerate(hits, start=1) if is_hit(c, item)), None))
        hit1, hit3 = sum(r == 1 for r in ranks), sum(r is not None for r in ranks)
        rerank_ms = statistics.median(rerank_times) * 1000
        total_ms = statistics.median(totals) * 1000
        label = "no reranker" if candidates is None else f"{candidates}" + {20: "  (v2.0-v2.4)", 10: "  (v2.5)"}.get(candidates, "")
        print(f"{label:<22}{f'{hit1}/61':>8}{f'{hit3}/61':>8}{rerank_ms:>12.0f}{total_ms:>12.0f}")
        rows.append({"candidates": candidates or 0, "hit1": hit1, "hit3": hit3,
                     "rerank_ms": round(rerank_ms, 1), "total_ms": round(total_ms, 1)})
    first_stage.candidates, reranker.candidates, reranker.enabled = CANDIDATES, config.RERANK_CANDIDATES, True

    # 61 questions aren't the whole scorecard: check the other retrieval checks too (Day 21)
    print(f"\n{'The rest of the Day 21 scorecard':<51}{'20 (v2.4)':>12}{'10 (v2.5)':>12}")
    scores = {}
    for candidates in (20, 10):
        reranker.candidates = candidates
        metrics = check_conversations(index, documents, V2) + check_tables(index) + check_images(index, documents)
        scores[candidates] = {m.key: m for m in metrics}
    reranker.candidates = config.RERANK_CANDIDATES
    for key, metric in scores[20].items():
        other = scores[10][key]
        mark = "" if other.value == metric.value else ("  ▲" if other.value > metric.value else "  ▼")
        print(f"   {key:<48}{cell(metric):>12}{cell(other):>12}{mark}")

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
