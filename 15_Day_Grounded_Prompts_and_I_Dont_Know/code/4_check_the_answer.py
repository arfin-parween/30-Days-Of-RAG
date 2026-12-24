"""Check a reply against its context, without another LLM call.

The replies below are EXAMPLES, written by hand in the v2 format to show what
models typically do. The context is real: Ask My Docs v1.6 retrieves it for
each question. Then grounding.check() verifies two things:

    1. every evidence quote appears in the context, word for word
    2. every number in the answer appears in the context (or in the question)

Run:  python 4_check_the_answer.py

No LLM needed. Try your own model's replies: paste them into EXAMPLES.
"""

from ask_my_docs import config
from ask_my_docs.evaluate import UNANSWERABLE_HARD, grade_reply, load_eval_set, load_unanswerable
from ask_my_docs.grounding import check
from ask_my_docs.hybrid import HybridStore
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import CURRENT_ONLY, attach_catalog
from ask_my_docs.parents import ParentStore
from ask_my_docs.prompt import build_context, parse_reply
from ask_my_docs.rerank import RerankStore
from ask_my_docs.vectorstore import ChromaStore

EXAMPLES = [
    ("a grounded answer",
     "How many vacation days do I get per year?",
     'Evidence: "Full-time employees receive 27 days of paid annual leave plus public holidays."\n'
     "Answer: You get 27 days of paid annual leave, plus public holidays."),
    ("an invented number",
     "What's the daily allowance when I travel abroad?",
     'Evidence: "When travelling abroad, employees receive a daily allowance of 45 euros."\n'
     "Answer: The daily allowance abroad is 45 euros."),
    ("a correct refusal",
     "Who is the CEO of Zentrova Labs?",
     "Evidence: none\nAnswer: I don't know based on the documents."),
    ("a corrected false premise",
     "How do I claim the 1,000 euro home office allowance?",
     'Evidence: "The company pays a one-time home office allowance of 640 euros, claimable during your first 90 days."\n'
     "Answer: The allowance is 640 euros, not 1,000. You can claim it during your first 90 days."),
    ("a partial answer",
     "Which tool manages feature flags, and which team owns it?",
     'Evidence: "New features are released behind feature flags, which are managed in a tool called Toggler."\n'
     "Answer: Feature flags are managed in Toggler. The documents don't say which team owns it."),
    ("a real fact, wrong question",
     "What is the daily allowance for business trips inside my own country?",
     'Evidence: "When travelling abroad, employees receive a daily allowance of 42 euros"\n'
     "Answer: The daily allowance is 42 euros."),
    ("no evidence at all",
     "Can I bring my dog to the Berlin office?",
     "Yes, dogs are welcome in all Zentrova offices."),
]

documents = attach_catalog(load_folder(config.DATA_DIR))
index = ParentStore(RerankStore(HybridStore(ChromaStore("children-200-contextual-of-sections", name="data"))))
index.sync(documents, quiet=True)
eval_items = {i["question"]: i for i in load_eval_set(documents) + load_unanswerable(UNANSWERABLE_HARD)}
eval_items.update({i["question"]: {**i, "kind": "off_topic"} for i in load_unanswerable()})

print("Example replies (written by hand), checked against the real retrieved context.\n")
for title, question, reply in EXAMPLES:
    context = build_context(index.search(question, config.TOP_K, where=CURRENT_ONLY))
    text, quotes = parse_reply(reply)
    result = check(text, quotes, context, question)
    mark = "✅" if result.ok and (result.refused or quotes) else "⚠️"
    print(f"{title.upper()}\nQ: {question}")
    print("   " + reply.replace("\n", "\n   "))
    print(f"   {mark} check: {result.summary()}")
    if question in eval_items:
        print(f"   grade (eval set): {'right' if grade_reply(eval_items[question], text) else 'WRONG'}")
    print()
