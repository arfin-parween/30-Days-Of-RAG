"""Which search query works best for follow-up messages?

data/eval/conversations.jsonl has 8 conversations of 4 turns (32 messages):
first questions, follow-ups ("And in Paris?", "How long are they valid?")
and topic switches ("Thanks! Different topic: ..."). Each message has a
standalone version written by hand, and the evidence that answers it.

This script replays every conversation (the reference replies stand in for
the assistant's answers) and searches with each strategy from
ask_my_docs/conversation.py, using the Ask My Docs retriever (v1.6 and later).

Run:  python 2_compare_strategies.py          (no LLM needed; saved to .cache/day18_strategies.json)
      python 2_compare_strategies.py --llm    (also let your LLM condense each message)
"""

import argparse
import json
from itertools import groupby

from ask_my_docs import config
from ask_my_docs.conversation import History, looks_like_follow_up, search_query, strip_switch
from ask_my_docs.evaluate import is_hit, load_eval_set
from ask_my_docs.hybrid import HybridStore
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import CURRENT_ONLY, attach_catalog
from ask_my_docs.parents import ParentStore
from ask_my_docs.rerank import RerankStore
from ask_my_docs.vectorstore import ChromaStore

parser = argparse.ArgumentParser()
parser.add_argument("--llm", action="store_true", help="add the condense strategy (an LLM call per follow-up)")
args = parser.parse_args()

documents = attach_catalog(load_folder(config.DATA_DIR))
index = ParentStore(RerankStore(HybridStore(ChromaStore("children-200-contextual-of-sections", name="data"))))
index.sync(documents, quiet=True)
turns = load_eval_set(documents, config.EVAL_DIR / "conversations.jsonl")
conversations = [list(g) for _, g in groupby(turns, key=lambda t: t["conversation"])]

strategies = {
    "last message only": "last",
    "previous + last message": "previous",
    "whole conversation": "all",
    "heuristic (follow-up detector)": "heuristic",
}
if args.llm:
    strategies[f"condense ({config.LLM_MODEL})"] = "condense"
strategies["standalone (hand-written)"] = None  # the upper bound for condensing

TYPES = ("first", "follow-up", "switch")
counts = {t: sum(turn["type"] == t for turn in turns) for t in TYPES}
print(f"\n{len(conversations)} conversations, {len(turns)} messages: "
      + ", ".join(f"{counts[t]} {t}" for t in TYPES) + "\n")
print(f"{'search with':<32}" + "".join(f"{f'{t} ({counts[t]})':>16}" for t in TYPES) + f"{'all':>8}{'hit@3':>8}")
print(f"{'':<32}" + "".join(f"{'hit@1':>16}" for _ in TYPES) + f"{'hit@1':>8}")

examples, saved = {}, {}
for name, strategy in strategies.items():
    ranks, queries = {}, {}
    for conversation in conversations:
        history = History()
        for turn in conversation:
            query = turn["standalone"] if strategy is None else search_query(turn["message"], history, strategy)
            hits = index.search(query, config.TOP_K, where=CURRENT_ONLY)
            key = (turn["conversation"], turn["turn"])
            ranks[key] = next((r for r, (c, _) in enumerate(hits, start=1) if is_hit(c, turn)), None)
            queries[key] = query
            history.add(turn["message"], query, turn["reply"])
    examples[name] = (ranks, queries)
    row = f"{name:<32}"
    saved[name] = {}
    for t in TYPES:
        group = [ranks[(x["conversation"], x["turn"])] for x in turns if x["type"] == t]
        saved[name][t] = sum(r == 1 for r in group) / len(group)
        row += f"{saved[name][t]:>16.0%}"
    every = list(ranks.values())
    print(row + f"{sum(r == 1 for r in every) / len(every):>8.0%}{sum(r is not None for r in every) / len(every):>8.0%}")

print("\nThe follow-up detector, message by message:")
for t in TYPES:
    group = [x for x in turns if x["type"] == t]
    switched = sum(strip_switch(x["message"])[0] for x in group)
    follow = sum(looks_like_follow_up(x["message"]) and not strip_switch(x["message"])[0] for x in group)
    print(f"   {t:<10} ({len(group):>2}): {follow:>2} detected as follow-up, {switched} as topic switch, "
          f"{len(group) - follow - switched:>2} as standalone")

ranks, queries = examples["heuristic (follow-up detector)"]
print("\nFollow-ups the heuristic still gets wrong (the right section not at #1):")
for x in turns:
    key = (x["conversation"], x["turn"])
    if x["type"] != "first" and ranks[key] != 1:
        print(f'   "{x["message"]}"  ->  searched "{queries[key]}"  (rank {ranks[key] or "not in top 3"})')

(config.CACHE_DIR / "day18_strategies.json").write_text(json.dumps(saved, indent=1), encoding="utf-8")