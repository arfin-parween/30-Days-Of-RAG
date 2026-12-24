"""Users don't type filters. They say "in the travel policy". Can we spot that?

Two ways:
  1. Rules: a few regular expressions (free, instant, predictable, brittle)
  2. Self-query: ask the LLM to write the filter (flexible, costs one LLM call,
     and its reply must be checked)

Run:  python 3_filters_from_the_question.py            (rules only)
      python 3_filters_from_the_question.py --llm      (also ask your LLM)
"""

import sys

from ask_my_docs import config
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import attach_catalog, filter_from_question, load_catalog, self_query
from ask_my_docs.vectorstore import ChromaStore

QUESTIONS = [
    "What does the handbook say about bringing pets to the office?",
    "According to the travel policy, how much is the daily allowance?",
    "What does the IT help centre say about printing?",
    "How long is an on-call shift in the engineering guide?",
    "What is the hotel limit in Paris?",                          # names no document
    "Does the handbook mention the travel policy?",               # names two: rules pick one
]

use_llm = "--llm" in sys.argv
departments = sorted({e["department"] for e in load_catalog().values()})
store = ChromaStore(name="data-day09")
store.sync(attach_catalog(load_folder(config.DATA_DIR)), quiet=True)

for question in QUESTIONS:
    where, phrase = filter_from_question(question)
    print(f"\nQ: {question}")
    print(f"   rules:      {where}" + (f"   (matched {phrase!r})" if phrase else ""))
    if use_llm:
        llm_where, reply = self_query(question, departments)
        print(f"   self-query: {llm_where}   (LLM said: {reply[:60]!r})")
    (top, score), *_ = store.search(question, 1)
    (top_f, score_f), *_ = store.search(question, 1, where=where) if where else [(top, score)]
    print(f"   top hit, no filter:   {score:.3f}  {top.label()}")
    print(f"   top hit, rule filter: {score_f:.3f}  {top_f.label()}")
