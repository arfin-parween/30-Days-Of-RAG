"""Judge the judge: how well does an LLM judge agree with people?

Runs the two judges from ask_my_docs/judge.py on the 36 human-labelled
answers in data/eval/judged_answers.jsonl:

    correctness    the answer vs the reference answer
    faithfulness   the answer vs the context Ask My Docs retrieves for the question

and compares their verdicts with the human labels, next to the best metrics
without an LLM (run 1_metrics_without_an_llm.py first to include those).

Run:  python 2_llm_judge.py
      python 2_llm_judge.py --show      (also print every verdict the judge got wrong, with its reason)

Needs an LLM: 72 calls. Use the strongest model you can for judging; a judge
weaker than the model it grades is a common mistake.
"""

import argparse
import json
from datetime import datetime

from ask_my_docs import config
from ask_my_docs.evaluate import JUDGED
from ask_my_docs.hybrid import HybridStore
from ask_my_docs.judge import judge_correctness, judge_faithfulness
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import CURRENT_ONLY, attach_catalog
from ask_my_docs.metrics import HEADER, agreement
from ask_my_docs.parents import ParentStore
from ask_my_docs.prompt import build_context
from ask_my_docs.rerank import RerankStore
from ask_my_docs.vectorstore import ChromaStore

parser = argparse.ArgumentParser()
parser.add_argument("--show", action="store_true", help="print the judge's wrong verdicts")
args = parser.parse_args()

documents = attach_catalog(load_folder(config.DATA_DIR))
index = ParentStore(RerankStore(HybridStore(ChromaStore("children-200-contextual-of-sections", name="data"))))
index.sync(documents, quiet=True)
items = [json.loads(line) for line in JUDGED.read_text(encoding="utf-8").splitlines() if line.strip()]

print(f"\nJudging {len(items)} answers with {config.LLM_MODEL}…")
results = []
for item in items:
    context = build_context(index.search(item["question"], config.TOP_K, where=CURRENT_ONLY))
    results.append({
        "correct": judge_correctness(item["question"], item["reference"], item["answer"]),
        "faithful": judge_faithfulness(context, item["answer"]),
    })

saved = config.CACHE_DIR / "day17_metrics.json"
baseline = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else None
compare = {"correct": "embedding similarity >= 0.85", "faithful": "number check (Day 15)"}

for label in ("correct", "faithful"):
    human = [i[label] for i in items]
    verdicts = [r[label] for r in results]
    unreadable = sum(v.ok is None for v in verdicts)
    print(f"\n{label.capitalize()}  ({sum(human)} yes, {len(human) - sum(human)} no, labelled by a person)\n")
    print(f"{'metric':<42}{HEADER}")
    if baseline:
        print(f"{compare[label]:<42}{agreement([b[compare[label]] for b in baseline], human).row()}")
    print(f"{'LLM judge (' + config.LLM_MODEL + ')':<42}{agreement([v.ok is True for v in verdicts], human).row()}")
    if unreadable:
        print(f"   ({unreadable} replies could not be read as JSON and count as 'no')")

if args.show:
    for label in ("correct", "faithful"):
        print(f"\nWhere the {label} judge disagrees with the person:")
        for item, r in zip(items, results):
            v = r[label]
            if (v.ok is True) != item[label]:
                print(f'\n   Q: {item["question"]}\n   A: {item["answer"]}')
                print(f"   person: {item[label]} ({item['why']}) · judge: {v.ok} ({v.reason})")

out = config.CACHE_DIR / "scorecards"
out.mkdir(parents=True, exist_ok=True)
path = out / f"{datetime.now():%Y%m%d-%H%M%S}-day17-judge.json"
path.write_text(json.dumps([{**i, **{f"judge_{k}": {"ok": v.ok, "reason": v.reason, "raw": v.raw}
                                     for k, v in r.items()}} for i, r in zip(items, results)], indent=1),
                encoding="utf-8")
print(f"\nSaved to .cache/scorecards/{path.name}")
