"""Why follow-up questions break retrieval, one conversation at a time.

Replays a conversation from data/eval/conversations.jsonl and shows, for each
message, the section Ask My Docs retrieves first when it searches:

    as typed       the message alone
    standalone     the hand-written standalone version (what a good rewrite gives)

Run:  python 1_follow_ups.py        (conversation 4: dogs, then a topic switch to passwords)
      python 1_follow_ups.py 6      (conversation 6: annual leave; any of 1 to 8)

No LLM needed.
"""

import sys

from ask_my_docs import config
from ask_my_docs.evaluate import is_hit, load_eval_set
from ask_my_docs.hybrid import HybridStore
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import CURRENT_ONLY, attach_catalog
from ask_my_docs.parents import ParentStore
from ask_my_docs.rerank import RerankStore
from ask_my_docs.vectorstore import ChromaStore

number = int(sys.argv[1]) if len(sys.argv) > 1 else 4
documents = attach_catalog(load_folder(config.DATA_DIR))
index = ParentStore(RerankStore(HybridStore(ChromaStore("children-200-contextual-of-sections", name="data"))))
index.sync(documents, quiet=True)
turns = [t for t in load_eval_set(documents, config.EVAL_DIR / "conversations.jsonl") if t["conversation"] == number]
if not turns:
    raise SystemExit("Choose a conversation from 1 to 8.")


def first_hit(query, turn):
    chunk, _ = index.search(query, config.TOP_K, where=CURRENT_ONLY)[0]
    return f"{'✅' if is_hit(chunk, turn) else '❌'} {chunk.label()}"


print(f"\nConversation {number}: the section retrieved first\n")
for turn in turns:
    print(f"👤 {turn['message']}   ({turn['type']})")
    print(f"   as typed:    {first_hit(turn['message'], turn)}")
    if turn["standalone"] != turn["message"]:
        print(f"   standalone:  {first_hit(turn['standalone'], turn)}   \"{turn['standalone']}\"")
    print(f"🤖 {turn['reply']}\n")
