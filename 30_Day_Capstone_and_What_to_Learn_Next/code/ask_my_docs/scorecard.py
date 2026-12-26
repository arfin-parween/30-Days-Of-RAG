"""The Ask My Docs scorecard (Day 21): every eval set from Weeks 1-3, in one run.

Week 1 had one number: hit@3 on 33 questions. Three weeks later there are twelve
eval files, and each day measured its own feature with its own script. This module
runs them all against one configuration of Ask My Docs, so that a single command
answers the question you ask after every change: did anything get worse?

    Setup       which features are on. WEEK1 is v1 (Day 7), WEEK2 is v1.6 (Day 14), V2 is v2.0
    run()       every check that needs no LLM, on one index of all the course documents
    run_llm()   end to end: your LLM answers 62 questions, graded as on Day 17
    compare()   a run against a baseline: which numbers went down
    save/load   runs are JSON: .cache/scorecards/ and data/eval/scorecard_baseline.json

Every number is a count ("31 of 33"), so a change of one question is visible, and a
Metric knows whether higher or lower is better ("off-topic questions refused" should
go up, "answerable questions refused" should stay at 0).
"""

import json
import statistics
import time
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime
from itertools import groupby
from pathlib import Path

from pydantic import BaseModel

from . import __version__, config
from .chunkers import CHUNKERS, children
from .citations import attribute
from .conversation import History, search_query
from .evaluate import (JUDGED, UNANSWERABLE_HARD, _norm, _read_jsonl, grade_reply, is_hit, load_eval_set,
                       load_unanswerable, reference_for)
from .grounding import check, relevance
from .hybrid import HybridStore
from .images import describe_images, find_images
from .loaders import load_folder
from .metadata import CURRENT_ONLY, attach_catalog
from .parents import ParentStore
from .prompt import build_context
from .rerank import RerankStore
from .structured import find_json, parse, ungrounded
from .vectorstore import ChromaStore

BASELINE = config.EVAL_DIR / "scorecard_baseline.json"
RUNS_DIR = config.CACHE_DIR / "scorecards"
PARENT_CHUNKER = "children-200-contextual-of-sections"
NO_ROWS = PARENT_CHUNKER + "-no-rows"  # tables stay plain text (before Day 19)
CHUNKERS[NO_ROWS] = lambda d: children(d, "sections", 200, with_context=True, rows=False)


@dataclass
class Setup:
    """Which features are on. Every field is one day's work."""
    name: str
    chunker: str = PARENT_CHUNKER     # with parents=False: any chunker from chunkers.py (Day 6)
    parents: bool = True              # search children, return their sections (Day 13)
    hybrid: bool = True               # BM25 + vectors, fused with RRF (Day 10)
    rerank: bool = True               # cross-encoder over the top 20 (Day 11)
    tables: bool = True               # tables as Markdown, one child chunk per row (Day 19)
    describe: str = "handwritten"     # how images become text: alt, handwritten or llm (Day 20)
    memory: str = "heuristic"         # how a follow-up becomes a search query (Day 18)
    gate: float | None = None         # refuse below this reranker score; off, as Day 15 advises
    checks: bool = True               # answer checks and computed citations (Days 15-16)
    structured: str = "grounded"      # plain = json.loads; grounded = find + schema + values (Day 19)

    def changes(self, other: "Setup") -> list[str]:
        return [f"{f.name}={getattr(self, f.name)}" for f in fields(self)
                if f.name != "name" and getattr(self, f.name) != getattr(other, f.name)]


# Day 30: Week 1 as the scorecard can rebuild it: recursive chunks, vectors only, nothing after Day 7
WEEK1 = Setup("week1", chunker="recursive-500", parents=False, hybrid=False, rerank=False, tables=False,
              describe="alt", memory="last", checks=False, structured="plain")
WEEK2 = Setup("week2", tables=False, describe="alt", memory="last", checks=False, structured="plain")
V2 = Setup("v2")


@dataclass
class Metric:
    check: str             # the group it belongs to, e.g. "tables"
    name: str              # what is counted
    value: int | None      # None: this setup doesn't have the feature
    n: int
    higher_is_better: bool = True
    day: str = ""
    failures: list[str] = field(default_factory=list)   # what went wrong, one line per question

    @property
    def score(self) -> float | None:
        return None if self.value is None else self.value / self.n

    @property
    def key(self) -> str:
        return f"{self.check} · {self.name}"


@dataclass
class Run:
    setup: Setup
    metrics: list[Metric]
    info: dict = field(default_factory=dict)   # timings and sizes: shown, never compared
    version: str = __version__
    date: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    def get(self, key: str) -> Metric | None:
        return next((m for m in self.metrics if m.key == key), None)


# ------------------------------------------------------------------ the index


def load_documents(setup: Setup) -> list:
    """All course documents: data/, data/tables/ (Day 19) and data/images/ (Day 20)."""
    docs = []
    for folder in (config.DATA_DIR, config.TABLES_DIR, config.IMAGES_DIR):
        docs += load_folder(folder, setup.tables)
    return attach_catalog([describe_images(doc, setup.describe) for doc in docs])


def build_index(setup: Setup, documents: list):
    chunker = setup.chunker if not setup.parents else (PARENT_CHUNKER if setup.tables else NO_ROWS)
    name = f"scorecard-{'tables' if setup.tables else 'text'}-{setup.describe}"
    vectors = ChromaStore(chunker, name=name)
    store = RerankStore(HybridStore(vectors) if setup.hybrid else vectors, enabled=setup.rerank)
    index = ParentStore(store) if setup.parents else store
    index.sync(documents, quiet=True)
    return index


def search(index, question: str, k: int = config.TOP_K):
    return index.search(question, k, where=CURRENT_ONLY)


# ------------------------------------------------------------------ the checks (no LLM)


def check_retrieval(index, documents) -> tuple[list[Metric], dict]:
    """Weeks 1-2: is the section with the evidence retrieved? 61 questions in three sets."""
    sets = {"everyday questions": "ask_my_docs_eval", "names and codes": "exact_terms",
            "messy questions": "messy_questions"}
    metrics, every, times, sizes, missed = [], [], [], [], []
    for label, file in sets.items():
        ranks, failures = [], []
        for item in load_eval_set(documents, config.EVAL_DIR / f"{file}.jsonl"):
            start = time.perf_counter()
            hits = search(index, item["question"])
            times.append(time.perf_counter() - start)
            sizes.append(sum(len(c.text) for c, _ in hits))
            rank = next((r for r, (c, _) in enumerate(hits, start=1) if is_hit(c, item)), None)
            ranks.append(rank)
            if rank != 1:
                failures.append(f'"{item["question"]}"  ->  #1 {hits[0][0].label()}  (answer: {item["source"]}, '
                                + (f"#{rank})" if rank else "not in the top 3)"))
            if rank is None:
                missed.append(failures[-1])
        metrics.append(Metric("retrieval", f"{label}: hit@1", sum(r == 1 for r in ranks), len(ranks),
                              day="1-14", failures=failures))
        every += ranks
    metrics.append(Metric("retrieval", "all 61: hit@3", sum(r is not None for r in every), len(every),
                          day="1-14", failures=missed))
    info = {"retrieval ms (median)": round(statistics.median(times) * 1000),
            "context characters (mean)": round(statistics.mean(sizes))}
    return metrics, info


def check_conversations(index, documents, setup: Setup) -> list[Metric]:
    """Day 18: 8 conversations; the reference replies stand in for the assistant's."""
    turns = load_eval_set(documents, config.EVAL_DIR / "conversations.jsonl")
    ranks, failures = {}, {}
    for _, conversation in groupby(turns, key=lambda t: t["conversation"]):
        history = History()
        for turn in conversation:
            query = search_query(turn["message"], history, setup.memory)
            hits = search(index, query)
            key = (turn["conversation"], turn["turn"])
            ranks[key] = is_hit(hits[0][0], turn)
            if not ranks[key]:
                failures[key] = f'"{turn["message"]}" ({turn["type"]})  ->  searched "{query}"  ->  #1 {hits[0][0].label()}'
            history.add(turn["message"], query, turn["reply"])
    follow = [(t["conversation"], t["turn"]) for t in turns if t["type"] == "follow-up"]
    return [Metric("conversations", "follow-ups: hit@1", sum(ranks[k] for k in follow), len(follow), day="18",
                   failures=[failures[k] for k in follow if k in failures]),
            Metric("conversations", "all messages: hit@1", sum(ranks.values()), len(ranks), day="18",
                   failures=list(failures.values()))]


def check_tables(index) -> list[Metric]:
    """Day 19: does the top chunk hold the row, the column and the value? Or the whole table?"""
    items = _read_jsonl(config.EVAL_DIR / "table_questions.jsonl")
    lookups, wholes, missed = 0, 0, {"lookup": [], "whole-table": []}
    n_lookups = sum(i["type"] == "lookup" for i in items)
    for item in items:
        top = search(index, item["question"])[0][0]
        text = _norm(top.text) if top.source == item["source"] else ""
        if item["type"] == "lookup":
            ok = bool(text) and all(_norm(item[key]) in text for key in ("row", "column", "value"))
            lookups += ok
        else:
            ok = bool(text) and all(_norm(row) in text for row in item["rows"])
            wholes += ok
        if not ok:
            missed[item["type"]].append(f'"{item["question"]}"  ->  #1 {top.label()}: '
                                        f'"{top.text.splitlines()[-1][:60]}"')
    return [Metric("tables", "lookups: answer in the top chunk", lookups, n_lookups, day="19",
                   failures=missed["lookup"]),
            Metric("tables", "whole-table questions: complete table", wholes, len(items) - n_lookups, day="19",
                   failures=missed["whole-table"])]


def check_images(index, documents) -> list[Metric]:
    """Day 20: is the image's section first, and is the answer in the context?"""
    guide = next(d for d in documents if d.metadata["source"] == "zentrova_visual_guide.md")
    sections = {ref.name: guide.text[:ref.start].rsplit("\n## ", 1)[1].split("\n", 1)[0].strip()
                for ref in find_images(guide)}
    items = _read_jsonl(config.EVAL_DIR / "image_questions.jsonl")
    first, in_context, not_first, missing = 0, 0, [], []
    for item in items:
        hits = search(index, item["question"])
        top = hits[0][0]
        if top.source == guide.metadata["source"] and top.title == sections[item["image"]]:
            first += 1
        else:
            not_first.append(f'"{item["question"]}"  ->  #1 {top.label()}  (image: {item["image"]})')
        if any(_norm(item["answer"]) in _norm(c.text) for c, _ in hits):
            in_context += 1
        else:
            missing.append(f'"{item["question"]}"  ->  "{item["answer"]}" is in none of the 3 sources')
    return [Metric("images", "image's section first", first, len(items), day="20", failures=not_first),
            Metric("images", "answer in the context", in_context, len(items), day="20", failures=missing)]


def check_gate(index, documents, setup: Setup) -> list[Metric]:
    """Day 15: what the relevance gate refuses before the LLM is called."""
    answerable = [i["question"] for f in ("ask_my_docs_eval", "exact_terms", "messy_questions")
                  for i in load_eval_set(documents, config.EVAL_DIR / f"{f}.jsonl")]
    off_topic = [i["question"] for i in load_unanswerable()]

    def refused(questions):
        if setup.gate is None or not setup.rerank:
            return []
        out = []
        for q in questions:
            search(index, q)
            score = relevance(index)
            if score is not None and score < setup.gate:
                out.append(f'"{q}"  (reranker score {score:.2f})')
        return out

    stopped, lost = refused(off_topic), refused(answerable)
    return [Metric("gate", "off-topic questions refused", len(stopped), len(off_topic), day="15"),
            Metric("gate", "answerable questions refused", len(lost), len(answerable),
                   higher_is_better=False, day="15", failures=lost)]


def check_answer_checks(index, setup: Setup) -> list[Metric]:
    """Day 15: the number check on 36 answers labelled by people (Day 17's set)."""
    items = _read_jsonl(JUDGED)
    bad = [i for i in items if not i["faithful"]]
    good = [i for i in items if i["faithful"]]

    def flags(group):
        return [bool(check(i["answer"], None, build_context(search(index, i["question"])),
                           i["question"]).unsupported_numbers) for i in group] if setup.checks else None

    caught, wrongly = flags(bad), flags(good)
    if caught is None:
        return [Metric("answer checks", "unfaithful answers flagged", None, len(bad), day="15"),
                Metric("answer checks", "faithful answers flagged", None, len(good), False, "15")]
    return [Metric("answer checks", "unfaithful answers flagged", sum(caught), len(bad), day="15",
                   failures=[f'"{i["answer"]}"  ({i["why"]})' for i, f in zip(bad, caught) if not f]),
            Metric("answer checks", "faithful answers flagged", sum(wrongly), len(good), False, "15",
                   failures=[f'"{i["answer"]}"' for i, f in zip(good, wrongly) if f])]


def check_citations(index, setup: Setup) -> list[Metric]:
    """Day 16: does the computed citation point to the section the claim comes from?"""
    claims = [c for c in _read_jsonl(config.EVAL_DIR / "claims.jsonl") if c["supported"]]
    if not setup.checks:
        return [Metric("citations", "claims cited to the right section", None, len(claims), day="16")]
    right, failures = 0, []
    for claim in claims:
        hits = search(index, claim["claim"])
        best = attribute([claim["claim"]], hits)[0]
        chunk = hits[best.source - 1][0]
        if chunk.source == claim["source"] and chunk.title == claim["section"]:
            right += 1
        else:
            failures.append(f'"{claim["claim"]}"  ->  {chunk.label()}  (from: {claim["section"]})')
    return [Metric("citations", "claims cited to the right section", right, len(claims), day="16",
                   failures=failures)]


class Office(BaseModel):
    office: str
    country: str
    office_manager: str
    desks: int


OFFICE_FIELDS = ("office", "country", "office_manager", "desks")


def read_reply(reply: str, source: str, how: str) -> dict | None:
    """plain: json.loads, anything that parses is accepted. grounded: Day 19's three layers."""
    if how == "plain":
        try:
            data = json.loads(reply.strip())
        except json.JSONDecodeError:
            return None
        return data if isinstance(data, dict) else None
    value, _ = parse(reply, Office)
    return None if value is None or ungrounded(value, source) else value.model_dump()


def check_structured(setup: Setup) -> list[Metric]:
    """Day 19: 20 JSON replies; how many wrong ones get through, how many good ones are lost?"""
    items = _read_jsonl(config.EVAL_DIR / "structured_replies.jsonl")
    accepted, lost = [], []
    for item in items:
        got, expected = read_reply(item["reply"], item["source"], setup.structured), item["expected"]
        if got is None:
            if expected is not None:
                lost.append(item["why"])
        elif expected is None or any(got.get(k) != expected[k] for k in OFFICE_FIELDS):
            accepted.append(item["why"])
    return [Metric("structured", "wrong replies accepted", len(accepted), len(items), False, "19", accepted),
            Metric("structured", "good replies rejected (retry)", len(lost), len(items), False, "19", lost)]


def run(setup: Setup, quiet: bool = False) -> Run:
    """Every check that needs no LLM, on one index of all the course documents."""
    say = (lambda *_: None) if quiet else (lambda text: print(f"   {text}", flush=True))
    start = time.perf_counter()
    say(f"{setup.name}: indexing")
    documents = load_documents(setup)
    index = build_index(setup, documents)
    say(f"{setup.name}: retrieval")
    metrics, info = check_retrieval(index, documents)
    say(f"{setup.name}: conversations, tables, images")
    metrics += check_conversations(index, documents, setup) + check_tables(index) + check_images(index, documents)
    say(f"{setup.name}: gate, answer checks, citations, structured outputs")
    metrics += check_gate(index, documents, setup) + check_answer_checks(index, setup)
    metrics += check_citations(index, setup) + check_structured(setup)
    info["documents"] = len(documents)
    info["seconds"] = round(time.perf_counter() - start)
    return Run(setup, metrics, info)


# ------------------------------------------------------------------ end to end (needs an LLM)


def run_llm(setup: Setup, judge: bool = False) -> list[Metric]:
    """Day 17: answer 62 questions with your LLM and grade the replies. Model-dependent."""
    from .judge import judge_correctness, judge_faithfulness
    from .pipeline import answer

    documents = load_documents(setup)
    index = build_index(setup, documents)
    items = [{**i, "kind": "answerable"} for i in load_eval_set(documents)]
    items += [{**i, "kind": "off_topic", "note": ""} for i in load_unanswerable()]
    items += load_unanswerable(UNANSWERABLE_HARD)
    rows = []
    for item in items:
        a = answer(item["question"], index, where=CURRENT_ONLY, min_relevance=setup.gate)
        row = {"kind": item["kind"], "right": grade_reply(item, a.text), "seconds": a.retrieve_s + a.generate_s,
               "checks_ok": a.check.ok, "citations_ok": a.citations.ok if a.citations else True}
        if judge:
            row["judge_correct"] = bool(judge_correctness(item["question"], reference_for(item), a.text).ok)
            row["judge_faithful"] = a.refused_early or bool(judge_faithfulness(a.context, a.text).ok)
        rows.append(row)
    answerable = [r for r in rows if r["kind"] == "answerable"]
    other = [r for r in rows if r["kind"] != "answerable"]
    metrics = [
        Metric("answers (LLM)", "answerable: right (phrase match)", sum(r["right"] for r in answerable), len(answerable), day="17"),
        Metric("answers (LLM)", "unanswerable: refused or corrected", sum(r["right"] for r in other), len(other), day="17"),
        Metric("answers (LLM)", "quotes and numbers check out", sum(r["checks_ok"] for r in rows), len(rows), day="15"),
        Metric("answers (LLM)", "citations check out", sum(r["citations_ok"] for r in rows), len(rows), day="16"),
    ]
    if judge:
        metrics += [Metric("answers (LLM)", "right (judge)", sum(r["judge_correct"] for r in rows), len(rows), day="17"),
                    Metric("answers (LLM)", "faithful (judge)", sum(r["judge_faithful"] for r in rows), len(rows), day="17")]
    return metrics


# ------------------------------------------------------------------ comparing runs


@dataclass
class Change:
    metric: Metric
    before: Metric
    status: str   # "worse", "better", "same", "new eval set"


def compare(now: Run, baseline: Run, tolerance: int = 0) -> list[Change]:
    """Every metric of the baseline, next to this run. tolerance: questions allowed to flip."""
    changes = []
    for before in baseline.metrics:
        metric = now.get(before.key)
        if metric is None or metric.value is None or before.value is None:
            continue
        if metric.n != before.n:
            changes.append(Change(metric, before, "new eval set"))
            continue
        delta = (metric.value - before.value) * (1 if metric.higher_is_better else -1)
        status = "worse" if delta < -tolerance else "better" if delta > 0 else "same"
        changes.append(Change(metric, before, status))
    return changes


def cell(metric: Metric | None) -> str:
    if metric is None or metric.value is None:
        return "-"
    return f"{metric.value}/{metric.n} {metric.score:>4.0%}"


def table(runs: list[Run], labels: list[str], marks: dict[str, str] | None = None) -> str:
    """The scorecard as text: one row per metric, one column per run."""
    marks = marks or {}
    width = 13
    lines = [f"{'':<52}" + "".join(f"{label:>{width}}" for label in labels)]
    group = None
    for metric in runs[0].metrics:
        if metric.check != group:
            group = metric.check
            lines.append(f"{group} (Day {metric.day})")
        arrow = "↑" if metric.higher_is_better else "↓"
        row = f"   {metric.name + ' ' + arrow:<49}" + "".join(f"{cell(r.get(metric.key)):>{width}}" for r in runs)
        lines.append(row + marks.get(metric.key, ""))
    return "\n".join(lines)


# ------------------------------------------------------------------ saving


def to_json(run: Run) -> str:
    return json.dumps({"version": run.version, "date": run.date, "setup": asdict(run.setup),
                       "info": run.info, "metrics": [asdict(m) for m in run.metrics]}, indent=1)


def save(run: Run, path: Path | None = None) -> Path:
    if path is None:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        path = RUNS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-scorecard-{run.setup.name}.json"
    path.write_text(to_json(run) + "\n", encoding="utf-8", newline="\n")  # same file on every OS
    return path


def load(path: Path = BASELINE) -> Run:
    data = json.loads(path.read_text(encoding="utf-8"))
    return Run(Setup(**data["setup"]), [Metric(**m) for m in data["metrics"]], data["info"],
               data["version"], data["date"])


def with_changes(base: Setup, name: str, **changes) -> Setup:
    """A copy of a setup with some fields changed: with_changes(V2, "no-rerank", rerank=False)."""
    return replace(base, name=name, **changes)
