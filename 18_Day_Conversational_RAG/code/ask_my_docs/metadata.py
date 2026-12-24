"""Document metadata and search filters (Day 9).

- attach_catalog(): add department, status and date from data/metadata/catalog.json
- parse_filter():   turn "department=it, updated>=20260101" into a Chroma `where`
- filter_from_question(): spot filters the user mentions, like "in the travel policy"
"""

import json
import re
from pathlib import Path

from . import config
from .chunkers import FILTER_KEYS  # noqa: F401  (the keys copied onto every chunk)
from .loaders import Document

# By default, never search documents marked as archived.
CURRENT_ONLY = {"status": {"$ne": "archived"}}


def load_catalog(path: Path = config.CATALOG) -> dict:
    if not path.exists():
        return {}
    return {k: v for k, v in json.loads(path.read_text(encoding="utf-8")).items() if not k.startswith("_")}


def attach_catalog(documents: list[Document], catalog: dict | None = None) -> list[Document]:
    """Copy each file's catalog entry into its Document's metadata.

    Dates are stored as numbers (2026-01-15 -> 20260115), because vector
    databases like Chroma can only compare numbers with < and >.
    """
    catalog = load_catalog() if catalog is None else catalog
    for doc in documents:
        entry = catalog.get(doc.metadata["source"], {})
        doc.metadata.setdefault("status", "current")
        for key, value in entry.items():
            doc.metadata[key] = int(value.replace("-", "")) if key == "updated" else value
    return documents


_COMPARE = {
    "$eq": lambda a, b: a == b, "$ne": lambda a, b: a != b,
    "$gt": lambda a, b: a is not None and a > b, "$gte": lambda a, b: a is not None and a >= b,
    "$lt": lambda a, b: a is not None and a < b, "$lte": lambda a, b: a is not None and a <= b,
    "$in": lambda a, b: a in b, "$nin": lambda a, b: a not in b,
}


def matches(meta: dict, where: dict | None) -> bool:
    """Does a chunk's metadata pass a Chroma-style where filter? (Day 10: BM25 needs it too.)"""
    if not where:
        return True
    for key, condition in where.items():
        if key == "$and":
            if not all(matches(meta, w) for w in condition):
                return False
        elif key == "$or":
            if not any(matches(meta, w) for w in condition):
                return False
        else:
            ops = condition if isinstance(condition, dict) else {"$eq": condition}
            if not all(_COMPARE[op](meta.get(key), value) for op, value in ops.items()):
                return False
    return True


def combine(*wheres: dict | None) -> dict | None:
    """AND several filters together (Chroma needs $and for more than one condition)."""
    parts = [w for w in wheres if w]
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else {"$and": parts}


_OPS = {">=": "$gte", "<=": "$lte", "!=": "$ne", ">": "$gt", "<": "$lt", "=": "$eq"}


def parse_filter(text: str) -> dict | None:
    """'department=it, updated>=20260101' -> a Chroma where filter."""
    conditions = []
    for part in filter(None, (p.strip() for p in text.split(","))):
        m = re.match(r"^(\w+)\s*(>=|<=|!=|=|>|<)\s*(.+)$", part)
        if not m:
            raise ValueError(f"Can't read filter {part!r}. Use key=value, key!=value or key>=number.")
        key, op, value = m.groups()
        value = value.strip()
        conditions.append({key: {_OPS[op]: int(value) if value.isdigit() else value}})
    return combine(*conditions)


# Phrases that name a document set explicitly. Deliberately strict: "trip" alone
# doesn't mean "only search the travel policy".
QUESTION_RULES = [
    (r"\btravel policy\b", {"department": "finance"}),
    (r"\bhandbook\b", {"department": "people"}),
    (r"\bIT (help|desk|centre|center)\b", {"department": "it"}),
    (r"\bengineering guide\b", {"department": "engineering"}),
]


def filter_from_question(question: str) -> tuple[dict | None, str]:
    """Return (where, the phrase that triggered it) if the question names a document set."""
    for pattern, where in QUESTION_RULES:
        m = re.search(pattern, question, re.IGNORECASE)
        if m:
            return where, m.group(0)
    return None, ""


SELF_QUERY_PROMPT = """You turn a question into a search filter. Documents belong to one department:
{departments}.

Reply with JSON only, like {{"department": "finance"}}. Use null if the question
does not clearly ask about one department's documents: {{"department": null}}.

Question: {question}"""


def self_query(question: str, departments: list[str]) -> tuple[dict | None, str]:
    """Ask the LLM for a filter. Returns (where, the LLM's raw reply).

    Never trust the reply blindly: if it isn't valid JSON or names a department
    that doesn't exist, we search without a filter rather than search nothing.
    """
    from .llm import ask_with_usage

    reply, _ = ask_with_usage(SELF_QUERY_PROMPT.format(departments=", ".join(departments), question=question))
    m = re.search(r"\{.*\}", reply, re.DOTALL)
    try:
        department = json.loads(m.group(0)).get("department") if m else None
    except (json.JSONDecodeError, AttributeError):
        department = None
    return ({"department": department} if department in departments else None), reply
