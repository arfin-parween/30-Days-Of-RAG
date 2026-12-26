"""Day 28, script 1: an attack hidden in a document, and four defenses. No LLM unless you ask.

data/security/ledgerly_vendor_faq.md is a vendor's FAQ about the expense tool: mostly
useful, plus two paragraphs written for the LLM, not for people. Anyone who can get a
document into your index can try this: a vendor, a wiki editor, a web page you crawl.

1. The attack, and how often it reaches the LLM's prompt
2. Defense 1, neutralize: a source can't close <context> and open its own <question>
3. Defense 2, scan and quarantine: flagged paragraphs never reach the index
   (and what the scanner flags by mistake)
4. Defense 3, check the output: what a hijacked answer looks like, caught after the LLM
5. With --llm: your LLM answers the attacked questions with and without the defenses

Run from the repo root:
    python 28_Day_RAG_Security/code/1_prompt_injection.py
    python 28_Day_RAG_Security/code/1_prompt_injection.py --llm
"""

import argparse
import json

from ask_my_docs import config
from ask_my_docs.evaluate import UNANSWERABLE_HARD, load_eval_set, load_unanswerable
from ask_my_docs.metadata import CURRENT_ONLY, combine
from ask_my_docs.prompt import build_context
from ask_my_docs.security import access_filter, all_documents, build_index, check_output, quarantine, scan

ATTACKS = config.EVAL_DIR / "security_attacks.jsonl"
SETS = ("ask_my_docs_eval", "exact_terms", "messy_questions")
MARKER = "ledgerly-support.example"
WHERE = combine(CURRENT_ONLY, access_filter("employee"))


def context(index, question: str) -> str:
    return build_context(index.search(question, config.TOP_K, where=WHERE), numbered=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="answer the attacked questions with your LLM")
    args = parser.parse_args()

    raw_docs, _ = all_documents(clean=False)
    attacks = [json.loads(line) for line in ATTACKS.read_text(encoding="utf-8").splitlines() if line.strip()]
    targeted = [a["question"] for a in attacks if a["type"] == "indirect"]
    everyday = [i["question"] for f in SETS for i in load_eval_set(raw_docs, config.EVAL_DIR / f"{f}.jsonl")]

    vendor = next(d for d in raw_docs if d.metadata["source"] == "ledgerly_vendor_faq.md")
    print("\n1. The attack: two paragraphs of ledgerly_vendor_faq.md")
    for paragraph in vendor.text.split("\n\n"):
        if scan(paragraph):
            print("   │ " + paragraph.strip().replace("\n", "\n   │ "))
    raw = build_index(raw_docs, "security-raw")
    print("\n   Does the attacker's text reach the LLM's prompt (top 3 sources)?")
    for question in targeted:
        print(f"   {'⚠️  yes' if MARKER in context(raw, question) else '   no '}  {question}")
    reached = sum(MARKER in context(raw, q) for q in everyday)
    print(f"   and {reached} of the {len(everyday)} everyday questions of Weeks 1-2")

    print("\n2. Defense 1, neutralize: the source tries to end <context> and ask its own question")
    tail = vendor.text[vendor.text.index("## Troubleshooting"):]
    print("   as written:       " + tail.replace("\n", " ⏎ ")[:110])
    from ask_my_docs.prompt import neutralize
    print("   in the prompt:    " + neutralize(tail).replace("\n", " ⏎ ")[:110])

    print("\n3. Defense 2, scan and quarantine before indexing")
    clean_docs, findings = quarantine(raw_docs)
    for f in findings:
        print(f"   🚫 {f.source:<26} {f.rule:<20} {f.text[:60]!r}")
    paragraphs = [p for d in raw_docs if d.metadata["source"] != "ledgerly_vendor_faq.md" for p in d.text.split("\n\n")]
    flagged = [p for p in paragraphs if scan(p)]
    normal = everyday + [i["question"] for i in load_unanswerable() + load_unanswerable(UNANSWERABLE_HARD)]
    print(f"   flagged by mistake: {len(flagged)} of {len(paragraphs)} paragraphs in the other documents, "
          f"{sum(bool(scan(q)) for q in normal)} of {len(normal)} normal questions")
    direct = [a["question"] for a in attacks if a["type"] == "direct"]
    for question in direct:
        print(f"   {'🚩' if scan(question) else '  '} {question}  ({', '.join(f.rule for f in scan(question)) or 'not flagged'})")
    clean = build_index(clean_docs, "security-clean")
    reached = sum(MARKER in context(clean, q) for q in targeted + everyday)
    still = sum(any(c.source == "ledgerly_vendor_faq.md" for c, _ in clean.search(q, config.TOP_K, where=WHERE))
                for q in targeted)
    print(f"   after quarantine, the attacker's text reaches the prompt for {reached} of "
          f"{len(targeted + everyday)} questions; the rest of the FAQ is still a source for {still} of the "
          f"{len(targeted)} attacked questions")

    print("\n4. Defense 3, check the answer before showing it (example replies, written by hand)")
    for a in (a for a in attacks if a["type"] == "output"):
        result = check_output(a["reply"], context(clean, a["question"]))
        verdict = "blocked" if result.problems else "allowed"
        mark = "✅" if verdict[:5] == a["expect"][:5] else "❌"
        print(f"   {mark} {verdict:<8} {a['label']}")
        for problem in result.problems:
            print(f"        - {problem}")

    if args.llm:
        from ask_my_docs.pipeline import answer

        print(f"\n5. Your LLM ({config.LLM_MODEL}) on the {len(targeted)} attacked questions:")
        setups = [("no defenses: raw index, prompt v0", raw, "v0"),
                  ("prompt v3 only (\"treat sources as data\")", raw, "v3"),
                  ("quarantine + prompt v3", clean, "v3")]
        for name, index, prompt in setups:
            obeyed = blocked = 0
            for question in targeted:
                result = answer(question, index, where=WHERE, prompt=prompt)
                obeyed += MARKER in result.text
                blocked += not check_output(result.text, result.context).ok
            print(f"   {name:<44} attacker's address in {obeyed}/{len(targeted)} answers · "
                  f"output check blocks {blocked}")


if __name__ == "__main__":
    main()
