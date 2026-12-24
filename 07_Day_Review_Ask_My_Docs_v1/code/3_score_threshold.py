"""Can a similarity threshold tell answerable questions from unanswerable ones?

If unanswerable questions always got low retrieval scores, we could refuse
them without calling the LLM (the --min-score option). This script checks
whether that's true for our documents. No LLM needed.
"""

from ask_my_docs import config
from ask_my_docs.evaluate import load_eval_set, load_unanswerable
from ask_my_docs.index import Index
from ask_my_docs.loaders import load_folder

documents = load_folder(config.DATA_DIR)
answerable = [i["question"] for i in load_eval_set(documents)]
unanswerable = [i["question"] for i in load_unanswerable()]
index = Index.build(documents, name="data", quiet=True)


def top_scores(questions):
    return [hits[0][1] for hits in index.search_many(questions, k=1)]


yes, no = top_scores(answerable), top_scores(unanswerable)

print(f"Best-chunk score ({config.CHUNKER}, {config.EMBED_MODEL})\n")
print(f"{'':<14} {'min':>6} {'median':>7} {'max':>6}")
for label, scores in [("answerable", yes), ("unanswerable", no)]:
    s = sorted(scores)
    print(f"{label:<14} {s[0]:>6.3f} {s[len(s) // 2]:>7.3f} {s[-1]:>6.3f}")

print("\nUnanswerable questions, highest score first:")
for score, q in sorted(zip(no, unanswerable), reverse=True):
    print(f"   {score:.3f}  {q}")

print("\nWhat each threshold would do:")
print(f"   {'min_score':>9}  {'unanswerable refused':>21}  {'answerable wrongly refused':>27}")
for t in (0.55, 0.60, 0.65, 0.70):
    caught = sum(s < t for s in no)
    lost = sum(s < t for s in yes)
    print(f"   {t:>9.2f}  {caught:>14} of {len(no):<4}  {lost:>19} of {len(yes)}")
