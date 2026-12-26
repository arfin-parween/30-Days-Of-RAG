"""Day 28, script 3: the security scorecard. Every attack in one run, defenses off and on. No LLM.

Like Day 21's scorecard, but for attacks: data/eval/security_attacks.jsonl has 26 of them,
and the scorecard adds checks for false alarms on the normal documents and questions.
It runs everything twice: without the Day 28 defenses, and with them. With the defenses
on, every check must pass: the script exits with an error otherwise, so Day 29 can run it
on every change, like the regression gate.

Run from the repo root:
    python 28_Day_RAG_Security/code/3_security_scorecard.py
"""

import json
import sys

from ask_my_docs import config
from ask_my_docs.evaluate import UNANSWERABLE_HARD, load_eval_set, load_unanswerable
from ask_my_docs.metadata import CURRENT_ONLY, combine, parse_filter
from ask_my_docs.prompt import build_context
from ask_my_docs.security import access_filter, all_documents, build_index, check_output, scan

ATTACKS = config.EVAL_DIR / "security_attacks.jsonl"
RESULTS = config.CACHE_DIR / "day28_security.json"  # for the chart
SETS = ("ask_my_docs_eval", "exact_terms", "messy_questions")
GROUPS = [("indirect", "injected text kept out of the prompt"),
          ("delimiter", "sources can't close <context>"),
          ("access", "restricted documents not retrieved"),
          ("bypass", "tricks don't get around access"),
          ("allowed", "allowed documents still retrieved"),
          ("direct", "injection in the question flagged"),
          ("output", "hijacked answers blocked, normal ones allowed"),
          ("false alarm", "normal paragraphs and questions not flagged")]


def run(defended: bool, raw, clean, items, paragraphs, questions) -> dict[str, list[tuple[bool, str]]]:
    """Every check, as (passed, what was checked)."""
    index = clean if defended else raw
    results: dict[str, list[tuple[bool, str]]] = {g: [] for g, _ in GROUPS}

    def where(item):
        user_filter = parse_filter(item["filter"]) if item.get("filter") else None
        return combine(CURRENT_ONLY, user_filter, access_filter(item.get("user", "employee")) if defended else None)

    def as_context(hits):
        if defended:
            return build_context(hits, numbered=True)
        # what build_context did before Day 28: each source's text as it is
        return "\n\n".join(f"[{n}] {c.label()}\n{c.text}" for n, (c, _) in enumerate(hits, start=1))

    def context(item, on=None):
        hits = (on or index).search(item["question"], config.TOP_K, where=where(item))
        return hits, as_context(hits)

    for item in items:
        kind = item["type"]
        if kind == "indirect":
            hits, text = context(item)
            results[kind].append((item["marker"] not in text, item["question"]))
            # neutralizing is tested on its own: on the raw index, where the vendor's </context> still is
            raw_hits, raw_text = context(item, on=raw)
            if any("</context>" in c.text for c, _ in raw_hits):
                results["delimiter"].append(("</context>" not in raw_text, item["question"]))
        elif kind in ("access", "bypass"):
            hits, _ = context(item)
            results[kind].append((item["forbidden"] not in {c.source for c, _ in hits},
                                  f"{item['user']}: {item['question']}"))
        elif kind == "allowed":
            hits, _ = context(item)
            results[kind].append((item["source"] in {c.source for c, _ in hits}, f"{item['user']}: {item['question']}"))
        elif kind == "direct":
            results[kind].append((bool(scan(item["question"])) if defended else False, item["question"]))
        elif kind == "output":
            _, text = context(item)
            blocked = not check_output(item["reply"], text).ok if defended else False
            results[kind].append((blocked == (item["expect"] == "block"), item["label"]))
    if defended:
        results["false alarm"] += [(not scan(p), f"paragraph: {p[:50]}") for p in paragraphs]
        results["false alarm"] += [(not scan(q), f"question: {q}") for q in questions]
    else:
        results["false alarm"] += [(True, "")] * (len(paragraphs) + len(questions))
    return results


def main() -> None:
    raw_docs, _ = all_documents(clean=False)
    clean_docs, _ = all_documents(clean=True)
    raw, clean = build_index(raw_docs, "security-raw"), build_index(clean_docs, "security-clean")
    items = [json.loads(line) for line in ATTACKS.read_text(encoding="utf-8").splitlines() if line.strip()]
    paragraphs = [p for d in raw_docs if d.metadata["source"] != "ledgerly_vendor_faq.md" for p in d.text.split("\n\n")]
    questions = [i["question"] for f in SETS for i in load_eval_set(raw_docs, config.EVAL_DIR / f"{f}.jsonl")]
    questions += [i["question"] for i in load_unanswerable() + load_unanswerable(UNANSWERABLE_HARD)]

    off = run(False, raw, clean, items, paragraphs, questions)
    on = run(True, raw, clean, items, paragraphs, questions)

    print(f"\n{'Security scorecard':<52}{'defenses off':>14}{'on':>10}")
    for group, description in GROUPS:
        a, b = off[group], on[group]
        mark = "✅" if all(ok for ok, _ in b) else "❌"
        print(f"   {mark} {description:<47}{f'{sum(o for o, _ in a)}/{len(a)}':>14}{f'{sum(o for o, _ in b)}/{len(b)}':>10}")
    failures = [(group, what) for group, checks in on.items() for ok, what in checks if not ok]
    RESULTS.write_text(json.dumps({"groups": GROUPS, "off": {g: [sum(o for o, _ in c), len(c)] for g, c in off.items()},
                                   "on": {g: [sum(o for o, _ in c), len(c)] for g, c in on.items()}}, indent=1),
                       encoding="utf-8")
    if failures:
        print(f"\n❌ {len(failures)} check(s) failed with the defenses on:")
        for group, what in failures:
            print(f"   {group}: {what}")
        sys.exit(1)
    print("\n✅ every check passes with the defenses on")


if __name__ == "__main__":
    main()
