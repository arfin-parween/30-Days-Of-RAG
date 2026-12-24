"""Day 19, script 3: getting JSON out of an LLM that code can rely on.

data/eval/structured_replies.jsonl has 20 replies a model might give when asked to
extract one office as JSON: {"office", "country", "office_manager", "desks"}.
10 are usable (some after a safe conversion, like "30" -> 30); 10 are not.
Four ways to read them, each adding one layer (see ask_my_docs/structured.py):

    json.loads the reply      what most first attempts do
    find the JSON             take the first {...} or [...], skipping prose and fences
    + schema (pydantic)       required fields, types, safe conversions
    + values in the source    every value must appear in the table row

Run from the repo root:
    python 19_Day_Structured_Outputs_and_Tables/code/3_structured_outputs.py
    python 19_Day_Structured_Outputs_and_Tables/code/3_structured_outputs.py --llm   (extract 6 rows with your LLM)
"""

import argparse
import json

from pydantic import BaseModel

from ask_my_docs import config
from ask_my_docs.evaluate import _read_jsonl
from ask_my_docs.structured import ask_structured, find_json, parse, schema_instructions, ungrounded

REPLIES = config.EVAL_DIR / "structured_replies.jsonl"
FIELDS = ("office", "country", "office_manager", "desks")


class Office(BaseModel):
    office: str
    country: str
    office_manager: str
    desks: int


def read_plain(reply: str, find: bool) -> dict | None:
    """json.loads, no schema: anything that parses to a JSON object is accepted."""
    text = find_json(reply) if find else reply.strip()
    try:
        data = json.loads(text) if text else None
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def read_schema(reply: str, source: str, grounded: bool) -> dict | None:
    value, _ = parse(reply, Office)
    if value is None or (grounded and ungrounded(value, source)):
        return None
    return value.model_dump()


STRATEGIES = {
    "json.loads the reply": lambda item: read_plain(item["reply"], find=False),
    "find the JSON": lambda item: read_plain(item["reply"], find=True),
    "+ schema (pydantic)": lambda item: read_schema(item["reply"], item["source"], grounded=False),
    "+ values in the source": lambda item: read_schema(item["reply"], item["source"], grounded=True),
}


def outcome(accepted: dict | None, expected: dict | None) -> str:
    if accepted is None:
        return "rejected, needed" if expected is None else "rejected, retry"
    same = expected is not None and all(accepted.get(k) == expected[k] for k in FIELDS)
    return "right" if same else "silently wrong"


def extract_with_llm() -> None:
    """Extract every office row with the LLM, with schema, grounding and one retry."""
    from ask_my_docs.chunkers import children
    from ask_my_docs.loaders import load_file

    doc = load_file(config.DATA_DIR / "tables" / "zentrova_offices.html")
    rows = [c for c in children(doc, rows=True) if c.meta.get("row")]
    print(f"\nExtracting {len(rows)} offices with {config.LLM_MODEL} (schema + grounding + 1 retry):")
    print(f"   the system prompt ends with the schema: {schema_instructions(Office).splitlines()[1][:70]}…")
    right = retried = 0
    for chunk in rows:
        truth = dict(pair.split(": ", 1) for pair in chunk.text.split("; "))
        result = ask_structured(f"Extract the office from this table row:\n{chunk.text}", Office,
                                system="You extract data from table rows.", source=chunk.text)
        ok = result.value is not None and result.value.desks == int(truth["Desks"]) \
            and result.value.office_manager == truth["Office manager"]
        right += ok
        retried += result.attempts > 1
        mark = "✅" if ok else "❌"
        shown = result.value.model_dump() if result.value else f"rejected: {result.errors[-1]}"
        print(f"   {mark} {result.attempts} attempt(s)  {shown}")
    print(f"   {right}/{len(rows)} right, {retried} needed a retry")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="also extract the 6 office rows with your LLM")
    args = parser.parse_args()

    items = _read_jsonl(REPLIES)
    usable = sum(item["expected"] is not None for item in items)
    print(f"{len(items)} replies: {usable} usable, {len(items) - usable} not\n")
    columns = ("right", "rejected, needed", "rejected, retry", "silently wrong")
    print(f"{'read with':<26}" + "".join(f"{c:>18}" for c in columns))
    results = {}
    for name, read in STRATEGIES.items():
        results[name] = [outcome(read(item), item["expected"]) for item in items]
        print(f"{name:<26}" + "".join(f"{results[name].count(c):>18}" for c in columns))
    print("\nright: the correct values · rejected, needed: a bad reply, caught · "
          "rejected, retry: a good reply\nrejected (costs a retry) · silently wrong: wrong or unusable values, accepted")

    for name in ("+ schema (pydantic)", "+ values in the source"):
        print(f"\n{name}:")
        for item, result in zip(items, results[name]):
            if result in ("silently wrong", "rejected, retry"):
                print(f"   {result:<16} {item['why']}")

    if args.llm:
        extract_with_llm()


if __name__ == "__main__":
    main()
