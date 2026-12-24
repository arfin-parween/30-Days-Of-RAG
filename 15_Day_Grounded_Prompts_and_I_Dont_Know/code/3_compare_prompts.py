"""Compare three system prompts on answerable AND unanswerable questions.

    v0  "Answer the question using the context."   (no rules)
    v1  the grounded prompt from Day 2              (context only, fixed refusal)
    v2  Day 15: evidence first, partial answers, false premises, near misses

Same retriever for all three (Ask My Docs v1.6, no gate), so only the prompt changes.
Each reply is graded by kind (evaluate.grade_reply):

    answerable      contains an accepted answer
    off-topic       refuses
    near miss       refuses
    false premise   refuses, or corrects the question
    partly          answers the known half AND says what's missing

Run:  python 3_compare_prompts.py                    (all three prompts, 62 questions each)
      python 3_compare_prompts.py --prompts v1,v2    (just these)
      python 3_compare_prompts.py --show v2          (also print every reply v2 got wrong)

Needs an LLM (186 calls for all three prompts). Results are saved to .cache/scorecards/.
"""

import argparse
import json
import statistics
import sys
from datetime import datetime

from ask_my_docs import config
from ask_my_docs.evaluate import UNANSWERABLE_HARD, grade_reply, load_eval_set, load_unanswerable
from ask_my_docs.hybrid import HybridStore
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
parser.add_argument("--prompts", default="v0,v1,v2", help="comma-separated: v0, v1, v2")
parser.add_argument("--show", default="", help="print the wrong replies of this prompt version")
args = parser.parse_args()
versions = [v.strip() for v in args.prompts.split(",")]
if unknown := set(versions) - set(PROMPTS):
    raise SystemExit(f"Unknown prompt version(s): {', '.join(unknown)}. Choose from {', '.join(PROMPTS)}.")

documents = attach_catalog(load_folder(config.DATA_DIR))
index = ParentStore(RerankStore(HybridStore(ChromaStore("children-200-contextual-of-sections", name="data"))))
index.sync(documents, quiet=True)
items = [{**i, "kind": "answerable"} for i in load_eval_set(documents)]
items += [{**i, "kind": "off_topic"} for i in load_unanswerable()]
items += load_unanswerable(UNANSWERABLE_HARD)
counts = {k: sum(i["kind"] == k for i in items) for k in KINDS}

print(f"\n{len(items)} questions per prompt · {config.LLM_MODEL} · retriever: {index.mode}, k={config.TOP_K}\n")
print(f"{'prompt':<8}" + "".join(f"{f'{name} ({counts[k]})':>19}" for k, name in KINDS.items())
      + f"{'all':>8}{'tokens':>8}")
report = {}
for version in versions:
    rows, tokens = [], []
    for n, item in enumerate(items, start=1):
        if sys.stdout.isatty():
            print(f"   {version}: {n}/{len(items)}", end="\r", flush=True)
        a = answer(item["question"], index, where=CURRENT_ONLY, min_relevance=None, prompt=version)
        rows.append({"question": item["question"], "kind": item["kind"], "reply": a.raw,
                     "good": grade_reply(item, a.text), "check": a.check.summary(expect_quotes=version == "v2")})
        if a.usage:
            tokens.append(a.usage["prompt_tokens"])
    report[version] = rows
    score = {k: sum(r["good"] for r in rows if r["kind"] == k) / counts[k] for k in KINDS}
    overall = sum(r["good"] for r in rows) / len(rows)
    print(f"{version:<8}" + "".join(f"{score[k]:>19.0%}" for k in KINDS) + f"{overall:>8.0%}"
          + (f"{statistics.mean(tokens):>8.0f}" if tokens else f"{'-':>8}"))

if args.show in report:
    print(f"\nReplies {args.show} got wrong:")
    for r in report[args.show]:
        if not r["good"]:
            print(f"\n[{KINDS[r['kind']]}] {r['question']}\n{r['reply']}\n   check: {r['check']}")

out = config.CACHE_DIR / "scorecards"
out.mkdir(parents=True, exist_ok=True)
path = out / f"{datetime.now():%Y%m%d-%H%M%S}-day15-prompts.json"
path.write_text(json.dumps(report, indent=1), encoding="utf-8")
print(f"\nSaved to .cache/scorecards/{path.name}")
