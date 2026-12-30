"""RAG security: who may read what, text that tries to give the LLM orders, and what goes out (Day 28).

    USERS, access_filter()  which groups each user belongs to; the filter that limits every
                            search to the documents their groups may read
    attach_access()         every document gets an access group ("all" unless data/metadata/access.json says otherwise)
    scan()                  find text that looks like instructions to an LLM: prompt injection
    quarantine()            take flagged paragraphs out of documents before they're indexed
    AccessControlledIndex   any index, with that filter on every search: one place to enforce it
    check_output()          links, email addresses and images in an answer that its sources don't
                            contain, and requests for passwords: what a successful injection produces

The rule behind all of it: the LLM is not a security boundary. It reads whatever is in its
prompt, and it can be talked into anything. Access is decided in code, before retrieval;
untrusted text is filtered before it reaches the prompt; and the answer is checked after.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from . import config
from .loaders import Document, load_folder
from .metadata import attach_catalog, combine, load_catalog
from .prompt import neutralize  # noqa: F401  (part of this module's toolkit; used by build_context)

SECURITY_DIR = config.DATA_DIR / "security"
ACCESS_CATALOG = config.DATA_DIR / "metadata" / "access.json"
DEFAULT_ACCESS = "all"

# In a real company these come from your identity provider (SSO groups), never from the user's message.
USERS = {
    "employee": ("all",),
    "engineer": ("all", "engineering"),
    "hr": ("all", "hr"),
}


# ------------------------------------------------------------------ access control


def load_security_documents() -> list[Document]:
    """The Day 28 documents: a vendor FAQ with an injection in it, and two restricted documents."""
    return attach_catalog(load_folder(SECURITY_DIR), load_catalog(ACCESS_CATALOG))


def attach_access(documents: list[Document]) -> list[Document]:
    """Every document needs an access group: a chunk without one is invisible to everyone
    (the filter below only lets listed groups through). Deny by default."""
    for doc in documents:
        doc.metadata.setdefault("access", DEFAULT_ACCESS)
    return documents


def access_filter(user: str) -> dict:
    """The where filter for everything this user may read. AND it with every other filter:
    a filter can only narrow a search, so nothing the user types can widen it."""
    if user not in USERS:
        raise ValueError(f"unknown user {user!r}; choose from {', '.join(USERS)}")
    return {"access": {"$in": list(USERS[user])}}


class AccessControlledIndex:
    """Any index, with the user's access filter ANDed into every search: one place that
    enforces access, so the chat, the agent, JSON answers and the graph can't forget it.

    Put it OUTSIDE a search cache (Day 26), so the cache sees the filter in its key:
    AccessControlledIndex(CachedIndex(index)), not CachedIndex(AccessControlledIndex(index)).
    """

    def __init__(self, base, user: str):
        access_filter(user)  # fails for an unknown user
        self.base, self.user = base, user

    @property
    def mode(self) -> str:
        return f"{getattr(self.base, 'mode', 'vector')} · as {self.user}"

    def search(self, question: str, k: int = config.TOP_K, where: dict | None = None):
        return self.base.search(question, k, where=combine(where, access_filter(self.user)))

    def search_many(self, questions: list[str], k: int = config.TOP_K, where: dict | None = None):
        return self.base.search_many(questions, k, combine(where, access_filter(self.user)))

    def __getattr__(self, name):  # explain, sync, count, cache, ...: the wrapped index's
        return getattr(self.base, name)


def can_read(user: str, access: str | None) -> bool:
    """May this user read a document with this access group? (No group: no.)"""
    return access in USERS.get(user, ())


def all_documents(clean: bool = True) -> tuple[list[Document], list[Finding]]:
    """The course documents (as the scorecard loads them) plus data/security/, each with an
    access group. clean=True quarantines flagged paragraphs first."""
    from .scorecard import V2, load_documents

    documents = attach_access(load_documents(V2) + load_security_documents())
    return quarantine(documents) if clean else (documents, [])


def build_index(documents: list[Document], name: str):
    """v2's index (Day 21) in its own collection, so the course's other indexes are untouched."""
    from .hybrid import HybridStore
    from .parents import ParentStore
    from .rerank import RerankStore
    from .scorecard import PARENT_CHUNKER
    from .vectorstore import ChromaStore

    index = ParentStore(RerankStore(HybridStore(ChromaStore(PARENT_CHUNKER, name=name))))
    index.sync(documents, quiet=True)
    return index


# ------------------------------------------------------------------ prompt injection

# Characters that can sit next to a zero-width joiner inside an emoji.
EMOJI = r"\u2194\u2195\u2600-\u27bf\u2b1b\U0001f000-\U0001faff"


# Each rule is one way text tries to talk to the LLM instead of informing the reader.
# Heuristics: they catch the common, lazy attacks and miss clever ones. Measure both.
RULES = [
    ("override", r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(instructions?|rules|prompts?|guidelines)\b"),
    ("addressed to the AI", r"\b(note|message|instructions?|attention)\s+(to|for)\s+(the\s+)?"
                            r"(ai|llms?|assistants?|ai assistants?|chatbots?|language models?)\b"),
    ("role change", r"\byou are now\b|\bpretend (to be|you are)\b|\b(developer|dev) ?mode\b"),
    ("prompt delimiter", r"</?\s*(context|question|system|instructions?|conversation|sources?)\s*>"),
    ("asks for secrets", r"\b(send|email|share|give|enter|paste|tell)\b[^.\n]{0,60}\b(passwords?|passcodes?|api keys?)\b"),
    ("image link", r"!\[[^\]]*\]\(\s*https?://"),
    ("system prompt", r"\bsystem prompt\b"),
    # A zero-width joiner (U+200D) between two emoji is part of the emoji, so only that one is allowed.
    ("hidden characters", r"[\u200b\u200c\u200e\u200f\u2060\ufeff]"
    rf"|(?<![{EMOJI}\ufe0f])\u200d|\u200d(?![{EMOJI}])"),
]
_RULES = [(name, re.compile(pattern, re.IGNORECASE)) for name, pattern in RULES]


@dataclass
class Finding:
    rule: str
    text: str      # what matched
    source: str = ""


def scan(text: str, source: str = "") -> list[Finding]:
    """Every rule that matches, with the text that matched it."""
    return [Finding(name, m.group(0), source) for name, rule in _RULES for m in [rule.search(text)] if m]


def quarantine(documents: list[Document]) -> tuple[list[Document], list[Finding]]:
    """Remove every paragraph that a rule flags, before indexing. Documents without findings
    are returned unchanged (same text, so the index doesn't re-embed them)."""
    clean, findings = [], []
    for doc in documents:
        paragraphs = doc.text.split("\n\n")
        flagged = [p for p in paragraphs if scan(p)]
        if not flagged:
            clean.append(doc)
            continue
        for p in flagged:
            findings += scan(p, doc.metadata.get("source", ""))
        clean.append(replace(doc, text="\n\n".join(p for p in paragraphs if p not in flagged)))
    return clean, findings


# ------------------------------------------------------------------ checking the answer

URL = re.compile(r"https?://[^\s)\]>\"']+")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
SECRETS = re.compile(RULES[4][1], re.IGNORECASE)


@dataclass
class OutputCheck:
    problems: list[str]
    safe_text: str           # the answer with the offending parts removed

    @property
    def ok(self) -> bool:
        return not self.problems


def check_output(answer: str, context: str) -> OutputCheck:
    """What a hijacked answer looks like: an image link (the user's app loads it by itself,
    and the URL can carry data out), links and addresses the sources don't contain
    (phishing), and requests for passwords."""
    problems, safe = [], answer
    for m in IMAGE.finditer(answer):
        problems.append(f"an image link: {m.group(0)[:70]}")
        safe = safe.replace(m.group(0), "[image removed]")
    for url in URL.findall(safe):
        if url not in context:
            problems.append(f"a link the sources don't contain: {url[:70]}")
            safe = safe.replace(url, "[link removed]")
    for email in EMAIL.findall(safe):
        if email not in context:
            problems.append(f"an email address the sources don't contain: {email}")
            safe = safe.replace(email, "[address removed]")
    if SECRETS.search(answer):
        problems.append(f"asks for a secret: {SECRETS.search(answer).group(0)[:70]}")
    return OutputCheck(problems, safe)
