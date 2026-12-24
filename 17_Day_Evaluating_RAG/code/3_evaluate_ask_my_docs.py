"""Evaluate Ask My Docs end to end: retrieval, answers, faithfulness and cost, on 62 questions.

The RAG triad, plus what it costs:

    context      was the right section retrieved?                  hit@3, from the eval labels
    correctness  is the answer right?                              phrase match, or the LLM judge
    faithfulness is every claim in the answer in the context?      the LLM judge
    checks       quotes, numbers, citations (Days 15-16)           code
    cost         latency and prompt tokens

Run:  python 3_evaluate_ask_my_docs.py                 (phrase match and checks only)
      python 3_evaluate_ask_my_docs.py --judge         (add the LLM judge: 2 more calls per question)
      python 3_evaluate_ask_my_docs.py --prompt v1     (evaluate another prompt)

Needs an LLM: 62 calls, 186 with --judge. Results are saved to .cache/scorecards/.
"""

import argparse
import json
import statistics
from datetime import datetime

from ask_my_docs import __version__, config
from ask_my_docs.evaluate import UNANSWERABLE_HARD, grade_reply, is_hit, load_eval_set, load_unanswerable, reference_for
from ask_my_docs.hybrid import HybridStore
from ask_my_docs.judge import judge_correctness, judge_faithfulness
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import CURRENT_ONLY, attach_catalog
from ask_my_docs.parents import ParentStore
from ask_my_docs.pipeline import answer
from ask_my_docs.prompt import PROMPTS
from ask_my_docs.rerank import RerankStore
from ask_my_docs.vectorstore import ChromaStore

KINDS = {"answerable": "answerable", "off_topic": "off-topic", "near_miss": "near miss",
         "false_premise": "false premise", "partial": "partly"}

parser = argparse.ArgumentParser()
parser.add_argument("--judge", action="store_true", help="also grade with the LLM judge")
parser.add_argument("--prompt", default=config.PROMPT, choices=list(PROMPTS))
args = parser.parse_args()

documents = attach_catalog(load_folder(config.DATA_DIR))
index = ParentStore(RerankStore(HybridStore(ChromaStore("children-200-contextual-of-sections", name="data"))))
index.sync(documents, quiet=True)
items = [{**i, "kind": "answerable"} for i in load_eval_set(documents)]
items += [{**i, "kind": "off_topic", "note": ""} for i in load_unanswerable()]
items += load_unanswerable(UNANSWERABLE_HARD)

print(f"\nAsk My Docs v{__version__} · prompt {args.prompt} · {config.LLM_MODEL} · {len(items)} questions"
      + (" · with LLM judge" if args.judge else ""))
rows = []
for item in items:
    a = answer(item["question"], index, where=CURRENT_ONLY, min_relevance=None, prompt=args.prompt)
    row = {"question": item["question"], "kind": item["kind"], "answer": a.raw,
           "hit": any(is_hit(c, item) for c, _ in a.hits) if item["kind"] == "answerable" else None,
           "phrase": grade_reply(item, a.text),
           "quotes_ok": not a.check.missing_quotes, "numbers_ok": not a.check.unsupported_numbers,
           "citations_ok": a.citations.ok if a.citations else None,
           "seconds": a.retrieve_s + a.generate_s, "tokens": a.usage.get("prompt_tokens")}
    if args.judge:
        row["judge_correct"] = judge_correctness(item["question"], reference_for(item), a.text).ok
        row["judge_faithful"] = judge_faithfulness(a.context, a.text).ok
    rows.append(row)


def share(values):
    values = [v for v in values if v is not None]
    return f"{sum(bool(v) for v in values) / len(values):.0%}" if values else "-"


print(f"\n{'':<16}{'n':>4}{'hit@3':>8}{'right (phrase)':>16}" + (f"{'right (judge)':>15}{'faithful':>10}" if args.judge else ""))
for kind, name in KINDS.items():
    group = [r for r in rows if r["kind"] == kind]
    line = f"{name:<16}{len(group):>4}{share(r['hit'] for r in group):>8}{share(r['phrase'] for r in group):>16}"
    if args.judge:
        line += f"{share(r['judge_correct'] for r in group):>15}{share(r['judge_faithful'] for r in group):>10}"
    print(line)
line = f"{'all':<16}{len(rows):>4}{share(r['hit'] for r in rows):>8}{share(r['phrase'] for r in rows):>16}"
if args.judge:
    line += f"{share(r['judge_correct'] for r in rows):>15}{share(r['judge_faithful'] for r in rows):>10}"
print(line)

tokens = [r["tokens"] for r in rows if r["tokens"]]
print(f"\nchecks: quotes found {share(r['quotes_ok'] for r in rows)} · no unsupported numbers "
      f"{share(r['numbers_ok'] for r in rows)} · citations ok {share(r['citations_ok'] for r in rows)}")
print(f"cost:   median {statistics.median(r['seconds'] for r in rows):.1f} s per answer"
      + (f" · {statistics.mean(tokens):,.0f} prompt tokens on average" if tokens else ""))
if args.judge:
    disagree = sum(r["phrase"] != r["judge_correct"] for r in rows)
    print(f"phrase match and judge disagree on {disagree} of {len(rows)} answers: read those first")

out = config.CACHE_DIR / "scorecards"
out.mkdir(parents=True, exist_ok=True)
path = out / f"{datetime.now():%Y%m%d-%H%M%S}-day17-ask-my-docs.json"
path.write_text(json.dumps({"version": __version__, "prompt": args.prompt, "model": config.LLM_MODEL,
                            "rows": rows}, indent=1), encoding="utf-8")
print(f"\nSaved to .cache/scorecards/{path.name}")
