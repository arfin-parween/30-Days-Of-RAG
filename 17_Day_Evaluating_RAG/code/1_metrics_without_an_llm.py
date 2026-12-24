"""How well do metrics without an LLM agree with people?

data/eval/judged_answers.jsonl has 36 answers to eval questions, written to
look like real model output, each labelled by a person:

    correct    does it answer the question the way the reference does?
    faithful   is every claim in it stated in the documents?

This script scores all 36 with every metric from Days 7-16 that needs no LLM,
and measures how often each metric agrees with the human label.

Run:  python 1_metrics_without_an_llm.py

No LLM needed. Verdicts are saved to .cache/day17_metrics.json, so that
2_llm_judge.py can compare the judge with them. Thresholds were set before
looking at the results; change them below and see how much they matter.
"""

import json

from ask_my_docs import config
from ask_my_docs.citations import answer_sentences, attribute
from ask_my_docs.evaluate import JUDGED, grade_reply, load_all
from ask_my_docs.grounding import check
from ask_my_docs.hybrid import HybridStore
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import CURRENT_ONLY, attach_catalog
from ask_my_docs.metrics import HEADER, agreement, similarity, token_f1
from ask_my_docs.parents import ParentStore
from ask_my_docs.prompt import build_context
from ask_my_docs.rerank import RerankStore
from ask_my_docs.vectorstore import ChromaStore

F1_MIN = 0.5           # a common cut-off for "mostly the same words"
SIMILARITY_MIN = 0.85  # bge-small: unrelated sentences score about 0.45, paraphrases 0.85+
SUPPORT_MIN = -5.0     # Day 16: below every supported claim in claims.jsonl

documents = attach_catalog(load_folder(config.DATA_DIR))
index = ParentStore(RerankStore(HybridStore(ChromaStore("children-200-contextual-of-sections", name="data"))))
index.sync(documents, quiet=True)
eval_items = load_all(documents)
items = [json.loads(line) for line in JUDGED.read_text(encoding="utf-8").splitlines() if line.strip()]

sims = similarity([i["answer"] for i in items], [i["reference"] for i in items])
rows = []
for item, sim in zip(items, sims):
    hits = index.search(item["question"], config.TOP_K, where=CURRENT_ONLY)
    numbers = check(item["answer"], None, build_context(hits), item["question"])
    support = [] if numbers.refused else [a.score for a in attribute(answer_sentences(item["answer"]), hits)]
    rows.append({
        "phrase match (Days 7, 15)": grade_reply(eval_items[item["question"]], item["answer"]),
        f"token F1 >= {F1_MIN}": token_f1(item["answer"], item["reference"]) >= F1_MIN,
        f"embedding similarity >= {SIMILARITY_MIN}": sim >= SIMILARITY_MIN,
        "number check (Day 15)": not numbers.unsupported_numbers,
        f"attribution score >= {SUPPORT_MIN:g} (Day 16)": all(s >= SUPPORT_MIN for s in support),
    })
for row in rows:
    row["number check + attribution"] = row["number check (Day 15)"] and row[f"attribution score >= {SUPPORT_MIN:g} (Day 16)"]

for label, metrics in (("correct", list(rows[0])[:3]), ("faithful", list(rows[0])[3:])):
    human = [i[label] for i in items]
    question = ("Correct: does the answer say what the reference says?" if label == "correct"
                else "Faithful: is every claim in the answer stated in the documents?")
    print(f"\n{question}  ({sum(human)} yes, {len(human) - sum(human)} no, labelled by a person)\n")
    print(f"{'metric':<42}{HEADER}")
    for name in metrics:
        print(f"{name:<42}{agreement([r[name] for r in rows], human).row()}")

print("\nfalse pass = the metric said yes, the person said no: a bad answer that looks good on your dashboard")
print("kappa = agreement corrected for chance: 1 is perfect, 0 is no better than guessing\n")

best = "phrase match (Days 7, 15)"
print(f"Answers {best} passed, that a person marked wrong:")
for item, row in zip(items, rows):
    if row[best] and not item["correct"]:
        print(f'   "{item["answer"]}"\n      ({item["why"]})')
print("\nAnswers the number check + attribution passed, that a person marked unfaithful:")
for item, row in zip(items, rows):
    if row["number check + attribution"] and not item["faithful"]:
        print(f'   "{item["answer"]}"  ({item["why"]})')

path = config.CACHE_DIR / "day17_metrics.json"
path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
print(f"\nSaved to .cache/{path.name}")