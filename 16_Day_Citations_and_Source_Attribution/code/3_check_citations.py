"""Check an answer's citations, and compute citations for an answer that has none.

The replies below are EXAMPLES, written by hand in the v3 format to show the
mistakes models make with citations. The numbered sources are real: Ask My
Docs v1.7's retriever finds them for each question.

    check_citations()  every [n] must exist, every sentence needs one, and each
                       evidence quote must be in the source it's attributed to
    attribute()        for each sentence, the source sentence that supports it
                       best, found by the reranker: no LLM, works with any reply

Run:  python 3_check_citations.py

No LLM needed. Paste your own model's replies into EXAMPLES to check them.
"""

from ask_my_docs import config
from ask_my_docs.citations import answer_sentences, attribute, check_citations, parse_evidence
from ask_my_docs.hybrid import HybridStore
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import CURRENT_ONLY, attach_catalog
from ask_my_docs.parents import ParentStore
from ask_my_docs.prompt import parse_reply
from ask_my_docs.rerank import RerankStore
from ask_my_docs.vectorstore import ChromaStore

EXAMPLES = [
    ("right citations, two sources",
     "Do I need the VPN at a hotel, and what is the hotel limit in Berlin?",
     'Evidence: [2] "Use the VPN client called Tunnelo whenever you work on public Wi-Fi, such as in cafes, hotels '
     'or airports." [1] "In Berlin, London and Lisbon the limit is 190 euros per night."\n'
     "Answer: Yes, use the Tunnelo VPN on hotel Wi-Fi [2]. The hotel limit in Berlin is 190 euros per night [1]."),
    ("a quote cited to the wrong source",
     "How much is the daily allowance abroad, and are meals included?",
     'Evidence: [1] "When travelling abroad, employees receive a daily allowance of 42 euros" '
     '[1] "Meals during business travel are covered up to 55 euros per day."\n'
     "Answer: The daily allowance abroad is 42 euros [1]. Meals are not included; they are covered separately, "
     "up to 55 euros per day [1]."),
    ("a source that doesn't exist",
     "How many vacation days do I get per year?",
     'Evidence: [1] "Full-time employees receive 27 days of paid annual leave plus public holidays."\n'
     "Answer: You get 27 days of paid annual leave [1]. Up to 6 unused days can be carried over [4]."),
    ("a sentence without a citation",
     "What happens if I lose my laptop?",
     'Evidence: [1] "If equipment is lost or stolen, report it to the IT desk within 24 hours"\n'
     "Answer: Report it to the IT desk within 24 hours [1]. Send an email to itdesk@zentrova.example."),
    ("no citations at all (a v2 reply)",
     "Do I need the VPN at a hotel, and what is the hotel limit in Berlin?",
     "Answer: Yes, use the Tunnelo VPN on hotel Wi-Fi. The hotel limit in Berlin is 190 euros per night."),
]

documents = attach_catalog(load_folder(config.DATA_DIR))
index = ParentStore(RerankStore(HybridStore(ChromaStore("children-200-contextual-of-sections", name="data"))))
index.sync(documents, quiet=True)

print("Example replies (written by hand), checked against the real numbered sources.\n")
for title, question, reply in EXAMPLES:
    hits = index.search(question, config.TOP_K, where=CURRENT_ONLY)
    text, _ = parse_reply(reply)
    report = check_citations(text, parse_evidence(reply), hits)
    print(f"{title.upper()}\nQ: {question}")
    for n, (chunk, _) in enumerate(hits, start=1):
        print(f"   [{n}] {chunk.label()}")
    print("   " + reply.replace("\n", "\n   "))
    if report.ok:
        print(f"   ✅ citations: {', '.join(f'[{n}]' for n in report.cited)} check out")
    for problem in report.problems():
        print(f"   ⚠️  {problem}")
    if not report.cited:  # no citations: compute them
        print("   computed citations (reranker):")
        for a in attribute(answer_sentences(text), hits):
            print(f'     "{a.sentence}"  ->  [{a.source}]  (score {a.score:.1f}: "{a.support[:50]}…")')
    print()
