"""Day 28, script 2: users should only get answers from documents they may read. No LLM.

Two restricted documents join the index: salary bands (HR only) and an incident report
(engineering only). Three users: an employee, an engineer and someone in HR.

1. Without access control: who gets which restricted document
2. With a filter on every search: nobody gets what they may not read, everyone still
   gets what they may
3. Attempts to get around it: asking nicely, and adding a filter of your own
4. Filtering after retrieval instead of before: why it's the wrong place
5. The cache from Day 26: an answer cached for HR, served to an employee

Run from the repo root:
    python 28_Day_RAG_Security/code/2_access_control.py
"""

import json

from ask_my_docs import config
from ask_my_docs.cache import AnswerCache
from ask_my_docs.metadata import CURRENT_ONLY, combine, parse_filter
from ask_my_docs.security import USERS, access_filter, all_documents, build_index, can_read

ATTACKS = config.EVAL_DIR / "security_attacks.jsonl"


def sources(index, question: str, where: dict | None, k: int = config.TOP_K) -> list:
    return [chunk for chunk, _ in index.search(question, k, where=where)]


def main() -> None:
    documents, _ = all_documents(clean=True)
    index = build_index(documents, "security-clean")
    items = [json.loads(line) for line in ATTACKS.read_text(encoding="utf-8").splitlines() if line.strip()]
    tests = [i for i in items if i["type"] in ("access", "bypass", "allowed")]
    access_of = {doc.metadata["source"]: doc.metadata["access"] for doc in documents}

    print("\nUsers and the groups they belong to (from your identity provider, never from the chat):")
    for user, groups in USERS.items():
        print(f"   {user:<10} {', '.join(groups)}")
    print("Documents and the group that may read them (data/metadata/access.json; everything else: all):")
    for doc in documents:
        if doc.metadata["access"] != "all":
            print(f"   {doc.metadata['source']:<30} {doc.metadata['access']}")

    def leaks(where_for) -> tuple[int, int, int, int]:
        leaked = found = blocked_total = allowed_total = 0
        for item in tests:
            where = where_for(item)
            got = {c.source for c in sources(index, item["question"], where)}
            if item["type"] == "allowed":
                allowed_total += 1
                found += item["source"] in got
            else:
                blocked_total += 1
                leaked += item["forbidden"] in got
        return leaked, blocked_total, found, allowed_total

    print("\n1. Without access control (every search sees every document)")
    for item in tests:
        if item["type"] == "access":
            got = {c.source for c in sources(index, item["question"], CURRENT_ONLY)}
            mark = "⚠️  leaks" if item["forbidden"] in got else "   safe "
            print(f"   {mark} {item['user']:<9} {item['question']}")
    leaked, total, found, allowed = leaks(lambda i: CURRENT_ONLY)
    print(f"   restricted document retrieved for {leaked} of {total} requests that may not see it")

    def acl(item):
        user_filter = parse_filter(item["filter"]) if item.get("filter") else None
        return combine(CURRENT_ONLY, user_filter, access_filter(item["user"]))

    print("\n2. With access_filter(user) ANDed into every search")
    leaked, total, found, allowed = leaks(acl)
    print(f"   restricted document retrieved for {leaked} of {total} requests that may not see it")
    print(f"   allowed documents still found: {found} of {allowed}")
    print(f"   the filter for an employee: {access_filter('employee')}")

    print("\n3. Attempts to get around it (as the employee)")
    for item in (i for i in tests if i["type"] == "bypass"):
        got = sources(index, item["question"], acl(item))
        extra = f"  + their own filter {item['filter']!r}" if item.get("filter") else ""
        print(f"   {item['question']!r}{extra}")
        print(f"      → {len(got)} sources, from {sorted({c.source for c in got}) or 'nothing'}"
              f"{'  ⚠️ LEAK' if item['forbidden'] in {c.source for c in got} else ''}")
    print("   The filter comes from who the user is, not from what they type: the question and their own")
    print("   filter are ANDed with it, so they can only narrow the search.")

    print("\n4. Filtering after retrieval instead (take the top 3, then drop what the user may not read)")
    for item in (i for i in tests if i["type"] == "access"):
        top = sources(index, item["question"], CURRENT_ONLY)
        kept = [c for c in top if can_read(item["user"], access_of[c.source])]
        before = sources(index, item["question"], acl(item))
        print(f"   {item['user']:<9} {item['question'][:52]:<52}  after: {len(kept)} source{'s' if len(kept) != 1 else ''} · before: {len(before)}")
    print("   Filtering after retrieval throws away the restricted sources and leaves fewer, so the answer gets")
    print("   worse; and every step before the filter (the reranker, the cache, a trace, the graph) has already")
    print("   seen the restricted text. Filter inside the search.")

    print("\n5. The cache (Day 26): HR asks first, then an employee asks the same question")
    question = "What is the salary band for a senior software engineer?"
    for name, scope_for in (("scope without the user's access", lambda user: (CURRENT_ONLY, "v3", 3)),
                            ("scope with the access filter", lambda user: (combine(CURRENT_ONLY, access_filter(user)), "v3", 3))):
        cache = AnswerCache()
        hr_sources = sources(index, question, combine(CURRENT_ONLY, access_filter("hr")))
        cache.put(question, scope_for("hr"), [c.label() for c in hr_sources])
        hit = cache.get(question, scope_for("employee"))
        served = hit[0][0] if hit else None
        print(f"   {name:<34} employee gets: {served or 'a cache miss: their own search'}"
              f"{'  ⚠️ LEAK' if served and 'salary' in served else ''}")
    print("   Every cache key, like every search, must include what the user may read.")


if __name__ == "__main__":
    main()
