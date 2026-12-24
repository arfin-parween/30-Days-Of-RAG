"""What does conversation history cost? Tokens of history per question, as a conversation grows.

Chains all 32 turns of data/eval/conversations.jsonl into one long
conversation and counts the tokens of the <conversation> block that goes into
each answer prompt, for three ways of keeping history:

    everything       every earlier turn
    last 3 turns     History(window=3), the Ask My Docs default
    last turn        only the turn before this one

Run:  python 3_history_budget.py

No LLM needed. The reference replies are short (about 60 characters); real
answers with evidence and citations are several times longer, so real
numbers grow faster; History(answer_chars=200) cuts long answers for that
reason. Results are saved to .cache/day18_history.json for the chart.
"""

import json

import tiktoken

from ask_my_docs import config
from ask_my_docs.conversation import History
from ask_my_docs.evaluate import load_eval_set
from ask_my_docs.loaders import load_folder

turns = load_eval_set(load_folder(config.DATA_DIR), config.EVAL_DIR / "conversations.jsonl")
encoding = tiktoken.get_encoding("cl100k_base")
policies = {"everything": dict(window=0),
            "last 3 turns": dict(window=3),
            "last turn": dict(window=1)}

history, tokens = History(), {name: [] for name in policies}
for turn in turns:
    for name, policy in policies.items():
        tokens[name].append(len(encoding.encode(history.as_text(**policy))) if history.turns else 0)
    history.add(turn["message"], turn["standalone"], turn["reply"])

print("\nTokens of conversation history in the prompt for question n\n")
print(f"{'question':>9}" + "".join(f"{name:>15}" for name in policies))
for n in (1, 2, 4, 8, 16, 24, 32):
    print(f"{n:>9}" + "".join(f"{tokens[name][n - 1]:>15,}" for name in policies))
print(f"{'total':>9}" + "".join(f"{sum(tokens[name]):>15,}" for name in policies)
      + "   <- history tokens sent over all 32 questions")

path = config.CACHE_DIR / "day18_history.json"
path.write_text(json.dumps(tokens), encoding="utf-8")
print(f"\nSaved to .cache/{path.name}")
