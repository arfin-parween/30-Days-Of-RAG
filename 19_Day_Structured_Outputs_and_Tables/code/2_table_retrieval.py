"""Day 19, script 2: can the retrieved chunk answer a question about a table?

Indexes the course documents plus the three table documents four ways and asks
the 30 questions in data/eval/table_questions.jsonl:

- 24 lookups, one cell each: "Who is the office manager in Porto?"
  A chunk can answer one only if it holds the row ("Porto"), the column name
  ("Office manager") and the value ("Inês Carvalho") together. Without the
  column name, "38" could be desks, bike spaces or a time.
- 6 whole-table questions: "Which office has the most desks?" need every row.

Run from the repo root:
    python 19_Day_Structured_Outputs_and_Tables/code/2_table_retrieval.py
"""

import json

import tiktoken

from ask_my_docs import config
from ask_my_docs.chunkers import CHUNKERS, children
from ask_my_docs.evaluate import _norm, _read_jsonl
from ask_my_docs.hybrid import HybridStore
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import CURRENT_ONLY, attach_catalog
from ask_my_docs.parents import ParentStore
from ask_my_docs.rerank import RerankStore
from ask_my_docs.vectorstore import ChromaStore

QUESTIONS = config.EVAL_DIR / "table_questions.jsonl"
NO_ROWS = "children-200-contextual-of-sections-no-rows"
CHUNKERS[NO_ROWS] = lambda d: children(d, "sections", 200, with_context=True, rows=False)
ENC = tiktoken.get_encoding("cl100k_base")


def answerable(chunk, item: dict) -> bool:
    """The chunk holds the row, the column name and the value together."""
    text = _norm(chunk.text)
    return chunk.source == item["source"] and all(_norm(item[key]) in text for key in ("row", "column", "value"))


def complete(chunk, item: dict) -> bool:
    """The chunk holds every row of the table."""
    text = _norm(chunk.text)
    return chunk.source == item["source"] and all(_norm(row) in text for row in item["rows"])


def load(tables: bool):
    documents = load_folder(config.DATA_DIR, tables) + load_folder(config.DATA_DIR / "tables", tables)
    return attach_catalog(documents)


def main() -> None:
    items = _read_jsonl(QUESTIONS)
    lookups = [i for i in items if i["type"] == "lookup"]
    wholes = [i for i in items if i["type"] == "whole-table"]
    print(f"{len(items)} questions: {len(lookups)} lookups, {len(wholes)} whole-table\n")

    rows_store = RerankStore(HybridStore(ChromaStore("children-200-contextual-of-sections", name="data-tables")))
    setups = [
        ("v1.10: tables as text, 200-char chunks", False,
         RerankStore(HybridStore(ChromaStore(NO_ROWS, name="data-tables-v110")))),
        ("Markdown tables, 200-char chunks", True,
         RerankStore(HybridStore(ChromaStore(NO_ROWS, name="data-tables")))),
        ("Markdown tables, one chunk per row", True, rows_store),
        ("rows, then the whole table (parents)", True, ParentStore(rows_store)),
    ]
    print(f"{'chunks':<40}{'lookups':>10}{'lookups':>10}{'whole table':>13}{'tokens':>9}")
    print(f"{'':<40}{'answer@1':>10}{'answer@3':>10}{'complete@1':>13}{'sent':>9}")
    saved = {}
    for name, tables, store in setups:
        store.sync(load(tables), quiet=True)
        at1 = at3 = whole = 0
        tokens, misses, by_source = [], [], {}
        for item in lookups:
            hits = store.search(item["question"], 3, where=CURRENT_ONLY)
            ok = bool(hits) and answerable(hits[0][0], item)
            at1 += ok
            at3 += any(answerable(chunk, item) for chunk, _ in hits)
            tokens.append(sum(len(ENC.encode(chunk.text)) for chunk, _ in hits))
            by_source.setdefault(item["source"], []).append(ok)
            if not ok:
                misses.append(f'{item["question"]}  ->  #1 was: {hits[0][0].text.splitlines()[-1][:70]}')
        for item in wholes:
            hits = store.search(item["question"], 3, where=CURRENT_ONLY)
            whole += bool(hits) and complete(hits[0][0], item)
            if not (hits and complete(hits[0][0], item)):
                misses.append(f'{item["question"]}  ->  #1 was: {hits[0][0].label()}')
        mean_tokens = sum(tokens) / len(tokens)
        print(f"{name:<40}{at1 / len(lookups):>10.0%}{at3 / len(lookups):>10.0%}"
              f"{whole / len(wholes):>13.0%}{mean_tokens:>9.0f}")
        saved[name] = {"answer@1": at1 / len(lookups), "answer@3": at3 / len(lookups),
                       "complete@1": whole / len(wholes), "tokens": mean_tokens, "misses": misses,
                       "by_source": {source: sum(oks) / len(oks) for source, oks in by_source.items()}}

    print("\nanswer@k: a top-k chunk holds the row, the column name and the value")
    print("complete@1: the top chunk holds every row of the table")
    print("tokens sent: the 3 chunks sent to the LLM for a lookup, on average")
    sources = list(saved[setups[0][0]]["by_source"])
    short = [s.split("_")[1].split(".")[0] for s in sources]  # zentrova_offices.html -> offices
    print(f"\n{'answer@1 by document':<40}" + "".join(f"{s:>12}" for s in short))
    for name in saved:
        print(f"{name:<40}" + "".join(f"{saved[name]['by_source'][s]:>12.0%}" for s in sources))
    last = setups[-1][0]
    print(f"\nWhat {last} gets wrong at #1:")
    for miss in saved[last]["misses"]:
        print(f"   {miss}")
    out = config.CACHE_DIR / "day19_tables.json"
    out.write_text(json.dumps(saved, indent=1), encoding="utf-8")
    print(f"\nSaved to {out.relative_to(config.REPO_ROOT)}")


if __name__ == "__main__":
    main()
