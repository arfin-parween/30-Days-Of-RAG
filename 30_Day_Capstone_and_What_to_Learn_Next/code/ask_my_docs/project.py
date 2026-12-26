"""Ask My Docs on your own documents (Day 30): the capstone.

A project is a folder with a project.json:

    {
      "name": "my-notes",
      "documents": ["docs/*"],             glob patterns, relative to the project folder
      "eval": "eval.jsonl",                questions with source and evidence (Day 6's format)
      "access": {"hr/*": "hr"},            optional: access groups by source pattern (Day 28)
      "trusted": ["notes/*"],              optional: sources you wrote yourself; scanned, but never quarantined
      "skip_sections": ["Recap"]           optional: Markdown sections (## headings) to leave out
    }

    init()        a new project folder: project.json, docs/, an empty eval.jsonl
    Project       load, scan, index and evaluate a project with v2's pipeline (Day 21)
    Report        what evaluate() found, as text for the terminal and Markdown for your README
    draft_questions()  your LLM drafts eval questions from your documents; you check them

Everything else is the course's code, unchanged: loaders (Day 5), parent chunks with
context (Day 13), hybrid search (Day 10), the reranker (Day 11), quarantine (Day 28).
"""

from __future__ import annotations

import fnmatch
import glob
import json
import os
import random
import re
import statistics
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel

from . import __version__, config
from .evaluate import _norm, is_hit, load_eval_set
from .images import describe_images
from .loaders import IMAGE_FILES, LOADERS, Document, load_file
from .metadata import CURRENT_ONLY
from .security import DEFAULT_ACCESS, Finding, quarantine

PROJECT_FILE = "project.json"


# ------------------------------------------------------------------ a new project


def init(folder: Path, name: str | None = None) -> Path:
    """Create a project folder you can fill: documents go in docs/, questions in eval.jsonl."""
    folder = Path(folder)
    if (folder / PROJECT_FILE).exists():
        raise SystemExit(f"{folder / PROJECT_FILE} already exists")
    (folder / "docs").mkdir(parents=True, exist_ok=True)
    settings = {"name": name or slug(folder.resolve().name), "documents": ["docs/*"], "eval": "eval.jsonl"}
    (folder / PROJECT_FILE).write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8", newline="\n")
    (folder / "eval.jsonl").touch()
    return folder / PROJECT_FILE


def slug(text: str) -> str:
    """A name Chroma accepts as part of a collection name: letters, digits and dashes."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "project"


def drop_sections(text: str, patterns: list[str]) -> str:
    """Leave out every '## ' section whose heading matches a pattern ("Recap", "Exercises*")."""
    parts = re.split(r"(?m)^(?=## )", text)
    return "".join(part for part in parts if not (
        part.startswith("## ") and any(fnmatch.fnmatch(part[3:].split("\n", 1)[0].strip(), p) for p in patterns)))


# ------------------------------------------------------------------ the project


@dataclass
class Project:
    folder: Path
    name: str
    patterns: list[str]
    eval_file: Path | None
    access: dict[str, str] = field(default_factory=dict)
    trusted: list[str] = field(default_factory=list)
    skip_sections: list[str] = field(default_factory=list)

    @classmethod
    def open(cls, folder: Path) -> "Project":
        folder = Path(folder)
        path = folder / PROJECT_FILE
        if not path.exists():
            raise SystemExit(f"no {PROJECT_FILE} in {folder}: create one with `2_my_project.py init {folder}`")
        data = json.loads(path.read_text(encoding="utf-8"))
        eval_file = folder / data["eval"] if data.get("eval") else None
        return cls(folder, slug(data.get("name", folder.name)), data["documents"], eval_file,
                   data.get("access", {}), data.get("trusted", []), data.get("skip_sections", []))

    def as_written(self) -> "Project":
        """The same project without trusted sources and skipped sections: to measure what they do."""
        return Project(self.folder, self.name, self.patterns, self.eval_file, self.access)

    def files(self) -> tuple[list[Path], list[Path]]:
        """(files to load, files skipped because no loader reads them)."""
        found = sorted({Path(p).resolve() for pattern in self.patterns
                        for p in glob.glob(str(self.folder / pattern), recursive=True) if Path(p).is_file()})
        loadable = [p for p in found if p.suffix.lower() in LOADERS]
        skipped = [p for p in found if p.suffix.lower() not in LOADERS and p.suffix.lower() not in IMAGE_FILES]
        return loadable, skipped

    def documents(self) -> list[Document]:
        """Every document, with a source name that's unique in the project (the path below
        the folder all the files share: two README.md files stay apart), status "current"
        so the usual filters apply, and an access group (default: everyone)."""
        files, _ = self.files()
        if not files:
            raise SystemExit(f"no documents match {self.patterns} in {self.folder}")
        base = Path(os.path.commonpath([str(p.parent) for p in files]))
        documents = []
        for path in files:
            doc = load_file(path)
            if self.skip_sections and doc.metadata["type"] == "md":
                doc.text = drop_sections(doc.text, self.skip_sections)
            source = path.relative_to(base).as_posix()
            doc.metadata.update(source=source, status="current",
                                access=next((group for pattern, group in self.access.items()
                                             if fnmatch.fnmatch(source, pattern)), DEFAULT_ACCESS))
            documents.append(describe_images(doc, "alt"))  # your images: their alt text (Day 20)
        return documents

    def is_trusted(self, source: str) -> bool:
        return any(fnmatch.fnmatch(source, pattern) for pattern in self.trusted)

    def load(self) -> tuple[list[Document], list[Finding]]:
        """The documents, with flagged paragraphs quarantined (Day 28), except in trusted
        sources: their findings are reported (rule "kept: ..."), and the text stays."""
        raw = self.documents()
        trusted = [d for d in raw if self.is_trusted(d.metadata["source"])]
        clean, findings = quarantine([d for d in raw if not self.is_trusted(d.metadata["source"])])
        kept = [Finding(f"kept: {f.rule}", f.text, f.source) for d in trusted
                for f in quarantine([d])[1]]
        self.raw = raw  # eval questions are checked against the documents as written
        order = {d.metadata["source"]: n for n, d in enumerate(raw)}
        return sorted(clean + trusted, key=lambda d: order[d.metadata["source"]]), findings + kept

    def index(self, documents: list[Document]):
        """v2's index (Day 21) in the project's own Chroma collection."""
        from .security import build_index
        return build_index(documents, f"project-{self.name}")

    def eval_items(self, documents: list[Document]) -> list[dict]:
        if self.eval_file is None or not self.eval_file.exists() or not self.eval_file.read_text(encoding="utf-8").strip():
            return []
        return load_eval_set(documents, self.eval_file)  # stops if a source or evidence is wrong

    def evaluate(self, index, documents: list[Document], findings: list[Finding], k: int = config.TOP_K) -> Report:
        # check sources and evidence against the documents as written: a question whose
        # answer was quarantined is a fair question, and it shows up as a miss
        items = self.eval_items(getattr(self, "raw", None) or documents)
        ranks, failures, times = [], [], []
        for item in items:
            start = time.perf_counter()
            hits = index.search(item["question"], k, where=CURRENT_ONLY)
            times.append(time.perf_counter() - start)
            rank = next((r for r, (chunk, _) in enumerate(hits, start=1) if is_hit(chunk, item)), None)
            ranks.append(rank)
            if rank != 1:
                top = hits[0][0].label() if hits else "nothing"
                failures.append(f'"{item["question"]}"  ->  #1 {top}  (answer in: {item["source"]}, '
                                + (f"#{rank})" if rank else f"not in the top {k})"))
        files, skipped = self.files()
        return Report(project=self.name, documents=len(documents), chunks=index.count(), skipped=[p.name for p in skipped],
                      findings=findings, questions=len(items), k=k,
                      hit1=sum(r == 1 for r in ranks), hitk=sum(r is not None for r in ranks),
                      mrr=sum(1 / r for r in ranks if r) / len(ranks) if ranks else 0.0,
                      failures=failures, median_ms=statistics.median(times) * 1000 if times else 0.0)


# ------------------------------------------------------------------ the report


@dataclass
class Report:
    project: str
    documents: int
    chunks: int
    skipped: list[str]
    findings: list[Finding]
    questions: int
    k: int
    hit1: int
    hitk: int
    mrr: float
    failures: list[str]
    median_ms: float

    def lines(self) -> list[str]:
        out = [f"{self.documents} documents, {self.chunks} chunks"
               + (f", skipped {len(self.skipped)} (no loader): {', '.join(self.skipped[:5])}" if self.skipped else "")]
        if self.findings:
            removed = [f for f in self.findings if not f.rule.startswith("kept: ")]
            kept = [f for f in self.findings if f.rule.startswith("kept: ")]
            for label, group in (("quarantined", removed), ("found in trusted sources, kept", kept)):
                if group:
                    rules = Counter(f.rule.removeprefix("kept: ") for f in group)
                    out.append(f"{len(group)} injection findings {label} (Day 28), in "
                               f"{len({f.source for f in group})} documents: "
                               + ", ".join(f"{rule} {n}" for rule, n in rules.most_common()))
        else:
            out.append("no paragraph looks like a prompt injection (Day 28's rules)")
        if not self.questions:
            out.append("no eval questions yet: write some in eval.jsonl, or draft them with `draft`")
            return out
        out.append(f"retrieval on {self.questions} questions: hit@1 {self.hit1}/{self.questions} "
                   f"({self.hit1 / self.questions:.0%}) · hit@{self.k} {self.hitk}/{self.questions} "
                   f"({self.hitk / self.questions:.0%}) · MRR {self.mrr:.2f} · median search {self.median_ms:.0f} ms")
        if self.failures:
            out.append("not first:")
            out += [f"   {line}" for line in self.failures]
        return out

    def markdown(self) -> str:
        """For your project's README: what you measured, and what still fails."""
        removed = sum(not f.rule.startswith("kept: ") for f in self.findings)
        rows = [("documents", f"{self.documents}"), ("chunks", f"{self.chunks}"),
                ("injection findings quarantined", f"{removed}"),
                ("injection findings kept (trusted sources)", f"{len(self.findings) - removed}"),
                ("eval questions", f"{self.questions}")]
        if self.questions:
            rows += [("hit@1", f"{self.hit1}/{self.questions} ({self.hit1 / self.questions:.0%})"),
                     (f"hit@{self.k}", f"{self.hitk}/{self.questions} ({self.hitk / self.questions:.0%})"),
                     ("MRR", f"{self.mrr:.2f}"), ("median search time", f"{self.median_ms:.0f} ms (your machine)")]
        text = [f"# Ask My Docs: {self.project}", "",
                f"Retrieval measured with Ask My Docs v{__version__} (30 Days of RAG): hybrid search, a reranker "
                "and parent sections.", "", "| | |", "|---|---|"]
        text += [f"| {name} | {value} |" for name, value in rows]
        if self.failures:
            text += ["", "## Questions where the right section wasn't first", ""]
            text += [f"- {line}" for line in self.failures]
        return "\n".join(text) + "\n"


# ------------------------------------------------------------------ drafting eval questions


class Draft(BaseModel):
    question: str
    evidence: str


DRAFT_SYSTEM = """You write evaluation questions for a search system. Reply with JSON only, matching this JSON schema:
{"question": "a question a real user might ask, answered by the section", "evidence": "a short phrase copied word for word from the section that answers it"}"""


def draft_questions(documents: list[Document], n: int = 10, seed: int = 0) -> tuple[list[dict], list[str]]:
    """Ask your LLM for one question per randomly chosen section. Each draft is checked
    like Day 19's structured outputs: valid JSON, and evidence that really is in the section.
    Drafts are a starting point: read every one, fix it or delete it, then add the questions
    only you would think of. (drafts, reasons drafts were dropped)"""
    from .chunkers import sections
    from .llm import ask_with_usage
    from .structured import parse

    pool = [(doc, chunk) for doc in documents for chunk in sections(doc) if len(chunk.text) > 200]
    random.Random(seed).shuffle(pool)
    drafts, dropped = [], []
    for doc, chunk in pool[:n]:
        reply, _ = ask_with_usage(f"<section>\n{chunk.text[:3000]}\n</section>", system=DRAFT_SYSTEM)
        draft, error = parse(reply, Draft)
        if draft is None:
            dropped.append(f"{chunk.label()}: {error}")
        elif _norm(draft.evidence) not in _norm(chunk.text):
            dropped.append(f"{chunk.label()}: evidence not in the section: {draft.evidence[:60]!r}")
        else:
            drafts.append({"question": draft.question, "source": doc.metadata["source"], "evidence": draft.evidence,
                           "answer": [draft.evidence], "draft": True})
    return drafts, dropped
