"""Day 27, script 1: trace one question through Ask My Docs, and read the trace.

A trace is the record of one request: a tree of spans, each one a timed step with
attributes. This script answers one question inside a trace, then shows it twice:
1. as a waterfall: which step ran when, inside which, and for how long
2. as the JSON that's stored: what you can search, count and alert on later

If no LLM is running, the generate span fails, and the trace shows exactly where.

Run from the repo root:
    python 27_Day_Observability_and_Tracing/code/1_trace_one_question.py
    python 27_Day_Observability_and_Tracing/code/1_trace_one_question.py "Who approves expenses over 500 euros?"
    python 27_Day_Observability_and_Tracing/code/1_trace_one_question.py --no-content
"""

import argparse
import json

from ask_my_docs.metadata import CURRENT_ONLY
from ask_my_docs.pipeline import answer
from ask_my_docs.scorecard import V2, build_index, load_documents
from ask_my_docs.tracing import TRACES_DIR, JsonlExporter, instrument, load_traces, trace, waterfall

OUT = TRACES_DIR / "day27_one_question.jsonl"


def shorten(value, limit: int = 70):
    """Long strings (the prompt, the reply) cut down for printing."""
    if isinstance(value, str) and len(value) > limit:
        return value[:limit].replace("\n", "\\n") + f"… ({len(value):,} characters)"
    if isinstance(value, list):
        return [shorten(v, limit) for v in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", default="Can I bring my dog to the office?")
    parser.add_argument("--no-content", action="store_true", help="store sizes and hashes instead of texts")
    args = parser.parse_args()

    documents = load_documents(V2)
    index = build_index(V2, documents)
    instrument()                        # library calls become spans from now on
    index.search("warm up", 3)          # the first search loads the models: not part of the trace

    try:
        with trace("answer", JsonlExporter(OUT), capture_content=not args.no_content) as t:
            t.root.content("question", args.question)
            result = answer(args.question, index, where=CURRENT_ONLY)
            t.root.content("answer", result.text)
    except SystemExit as error:         # the LLM client exits when it can't reach the LLM
        print(f"(the answer failed: {error})")

    data = load_traces(OUT)[-1]
    print(f"\n1. The waterfall: {args.question!r}\n")
    print(waterfall(data))

    print(f"\n2. What's stored: one line of JSON per trace, in {OUT.relative_to(OUT.parents[2]).as_posix()}\n")
    print(f"   trace_id {data['trace_id']} · started {data['started']} · "
          f"{len(data['spans'])} spans · {len(json.dumps(data)):,} bytes")
    for s in data["spans"]:
        if s["name"] in ("answer", "retrieve", "generate", "check"):
            print(f"\n   {s['name']}  (span {s['span_id']}, parent {s['parent_id']}, {s['status']})")
            for key, value in s["attributes"].items():
                print(f"      {key:<28} {shorten(value)}")
            if s["error"]:
                print(f"      {'error':<28} {s['error']}")


if __name__ == "__main__":
    main()
