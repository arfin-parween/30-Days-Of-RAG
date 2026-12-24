"""The Ask My Docs scorecard: retrieval, answers and refusals in one report.

Run:  python 5_scorecard.py                    (full scorecard: calls your LLM 41 times)
      python 5_scorecard.py --retrieval-only   (no LLM needed, takes seconds)
      python 5_scorecard.py --details          (also list every failure)
      python 5_scorecard.py --chunker sections --k 5

Each run is saved as JSON in .cache/scorecards/, so later days can compare
against this baseline.
"""

import argparse
import json
from datetime import datetime

from ask_my_docs import __version__, config
from ask_my_docs.chunkers import CHUNKERS
from ask_my_docs.evaluate import (
    hit_rate,
    is_correct,
    is_refusal,
    load_eval_set,
    load_unanswerable,
    mrr,
    run_retrieval_eval,
)
from ask_my_docs.index import Index
from ask_my_docs.vectorstore import ChromaStore
from ask_my_docs.loaders import load_folder
from ask_my_docs.pipeline import answer

parser = argparse.ArgumentParser()
parser.add_argument("--chunker", default=config.CHUNKER, choices=list(CHUNKERS))
parser.add_argument("--k", type=int, default=config.TOP_K)
parser.add_argument("--min-score", type=float, default=config.MIN_SCORE)
parser.add_argument("--store", choices=["chroma", "numpy"], default="chroma")
parser.add_argument("--retrieval-only", action="store_true", help="skip the LLM part")
parser.add_argument("--details", action="store_true", help="list every failure")
args = parser.parse_args()

documents = load_folder(config.DATA_DIR)
answerable, unanswerable = load_eval_set(documents), load_unanswerable()
if args.store == "chroma":
    index = ChromaStore(args.chunker, name="data")
    index.sync(documents, quiet=True)
else:
    index = Index.build(documents, args.chunker, name="data", quiet=True)

# ---------------------------------------------------------------- retrieval
retrieval = run_retrieval_eval(answerable, index)
report = {
    "version": __version__,
    "date": datetime.now().isoformat(timespec="seconds"),
    "settings": {"store": args.store, "chunker": args.chunker, "k": args.k, "min_score": args.min_score,
                 "embed_model": config.EMBED_MODEL, "llm_model": None},
    "retrieval": {"hit@1": hit_rate(retrieval, 1), f"hit@{args.k}": hit_rate(retrieval, args.k),
                  "mrr": mrr(retrieval)},
}
failures = [f"retrieval  {r.question}  (rank {r.rank or '>10'})" for r in retrieval
            if not r.rank or r.rank > args.k]

# ------------------------------------------------------------------ answers
if not args.retrieval_only:
    report["settings"]["llm_model"] = config.LLM_MODEL
    print(f"Asking {config.LLM_MODEL} {len(answerable) + len(unanswerable)} questions ", end="", flush=True)
    correct = false_refusals = right_refusals = 0
    seconds, tokens = [], []
    rows = []
    for item in answerable:
        a = answer(item["question"], index, args.k, args.min_score)
        ok, refused = is_correct(a.text, item["answer"]), is_refusal(a.text)
        correct += ok
        false_refusals += refused
        if not a.refused_early:
            seconds.append(a.generate_s)
            tokens.append(a.usage.get("prompt_tokens", 0))
        if not ok:
            failures.append(f"{'refused' if refused else 'answer':<10} {item['question']}  → {a.text[:90]}")
        rows.append({"question": item["question"], "answer": a.text, "correct": ok})
        print(".", end="", flush=True)
    for item in unanswerable:
        a = answer(item["question"], index, args.k, args.min_score)
        refused = is_refusal(a.text)
        right_refusals += refused
        if not refused:
            failures.append(f"{'made up':<10} {item['question']}  → {a.text[:90]}")
        rows.append({"question": item["question"], "answer": a.text, "refused": refused})
        print(".", end="", flush=True)
    print("\n")
    report["answers"] = {
        "correct": correct / len(answerable),
        "false_refusals": false_refusals / len(answerable),
        "refused_unanswerable": right_refusals / len(unanswerable),
        "avg_generate_s": sum(seconds) / len(seconds) if seconds else 0.0,
        "avg_prompt_tokens": sum(tokens) / len(tokens) if tokens else 0,
    }
    report["rows"] = rows

# ------------------------------------------------------------------- report
s, r = report["settings"], report["retrieval"]
print(f"┌─ Ask My Docs v{__version__} scorecard {'─' * 33}")
print(f"│ {s['store']} · {s['chunker']} · k={s['k']} · min_score={s['min_score']} · {s['embed_model']}")
if s["llm_model"]:
    print(f"│ LLM: {s['llm_model']}")
print("│")
print(f"│ Retrieval ({len(answerable)} questions)")
print(f"│   hit@1 {r['hit@1']:>6.0%}    hit@{args.k} {r[f'hit@{args.k}']:>6.0%}    MRR {r['mrr']:.2f}")
if "answers" in report:
    a = report["answers"]
    print("│")
    print(f"│ Answers ({len(answerable)} answerable questions)")
    print(f"│   correct            {a['correct']:>6.0%}")
    print(f"│   refused wrongly    {a['false_refusals']:>6.0%}")
    print(f"│ Refusals ({len(unanswerable)} unanswerable questions)")
    print(f"│   said I don't know  {a['refused_unanswerable']:>6.0%}")
    print("│")
    print(f"│ Cost: {a['avg_prompt_tokens']:.0f} prompt tokens and {a['avg_generate_s']:.1f} s per answer")
print("└" + "─" * 60)

if args.details and failures:
    print(f"\nFailures ({len(failures)}):")
    for line in failures:
        print("  ✗ " + line)

out = config.CACHE_DIR / "scorecards"
out.mkdir(parents=True, exist_ok=True)
name = f"{datetime.now():%Y%m%d-%H%M%S}-{s['chunker']}-k{s['k']}-{(s['llm_model'] or 'retrieval').replace(':', '_').replace('/', '_')}.json"
(out / name).write_text(json.dumps(report, indent=2), encoding="utf-8")
print(f"\nSaved to .cache/scorecards/{name}")
