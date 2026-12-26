"""Tracing: record what every request did, step by step, to see why an answer was slow or wrong (Day 27).

    trace()          start a trace: one per question. Everything inside it is recorded
    span()           a timed step inside the current trace, with attributes. Outside a
                     trace it does nothing, so instrumented code costs almost nothing untraced
    instrument()     wrap library functions we don't want to edit (embedding, vector search,
                     BM25, the reranker) in spans: automatic instrumentation
    JsonlExporter    write each finished trace as one line of JSON, with sampling
    waterfall()      a trace as text: nested spans with timing bars
    load_traces()    read traces back, to analyze them
    record_feedback() a user's thumbs up or down, tied to the trace of the answer

Attribute names follow OpenTelemetry's semantic conventions for generative AI where they
exist (gen_ai.request.model, gen_ai.usage.input_tokens, ...), so these traces map directly
onto OpenTelemetry and the LLM observability tools built on it.
"""

import hashlib
import json
import random
import secrets
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import config

TRACES_DIR = config.CACHE_DIR / "traces"


@dataclass
class Span:
    name: str
    span_id: str
    parent_id: str | None
    start_ms: float                       # since the trace started
    duration_ms: float = 0.0
    attributes: dict = field(default_factory=dict)
    status: str = "ok"                    # "ok" or "error"
    error: str = ""
    capture_content: bool = True

    def set(self, attributes: dict | None = None, **more) -> None:
        """Add attributes: span.set({"gen_ai.request.model": "llama3.2"}, k=3)."""
        self.attributes.update(attributes or {}, **more)

    def content(self, key: str, text: str) -> None:
        """Record a text (a question, a prompt, an answer), or only its size and hash if the
        trace doesn't capture content: enough to count and group, without storing what users wrote."""
        if self.capture_content:
            self.attributes[key] = text
        else:
            self.attributes[key] = {"chars": len(text), "sha256": hashlib.sha256(text.encode()).hexdigest()[:12]}


class _NoSpan:
    """What span() gives you outside a trace: accepts everything, records nothing."""

    def set(self, attributes=None, **more):
        pass

    def content(self, key, text):
        pass


NO_SPAN = _NoSpan()


@dataclass
class Trace:
    name: str
    trace_id: str = field(default_factory=lambda: secrets.token_hex(16))
    started: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="milliseconds"))
    spans: list[Span] = field(default_factory=list)
    capture_content: bool = True
    _t0: float = field(default_factory=time.perf_counter, repr=False)
    _root: Span | None = field(default=None, repr=False)

    @property
    def root(self) -> Span:
        """The span around the whole request: add the request's own attributes here."""
        return self._root

    def to_dict(self) -> dict:
        spans = sorted(self.spans, key=lambda s: s.start_ms)
        return {"trace_id": self.trace_id, "name": self.name, "started": self.started,
                "duration_ms": round(self.root.duration_ms, 2),
                "status": "error" if any(s.status == "error" for s in spans) else "ok",
                "spans": [{"name": s.name, "span_id": s.span_id, "parent_id": s.parent_id,
                           "start_ms": round(s.start_ms, 2), "duration_ms": round(s.duration_ms, 2),
                           "status": s.status, "error": s.error, "attributes": s.attributes} for s in spans]}


_trace: ContextVar[Trace | None] = ContextVar("trace", default=None)
_span: ContextVar[Span | None] = ContextVar("span", default=None)


@contextmanager
def span(name: str, attributes: dict | None = None, **more):
    """A child of the span that's running now. Records its duration, and the error if one escapes."""
    current = _trace.get()
    if current is None:
        yield NO_SPAN
        return
    parent = _span.get()
    s = Span(name, secrets.token_hex(8), parent.span_id if parent else None,
             (time.perf_counter() - current._t0) * 1000, capture_content=current.capture_content)
    s.set(attributes, **more)
    token = _span.set(s)
    start = time.perf_counter()
    try:
        yield s
    except BaseException as error:  # SystemExit too: the LLM client exits when it can't connect
        s.status, s.error = "error", f"{type(error).__name__}: {error}"[:300]
        raise
    finally:
        s.duration_ms = (time.perf_counter() - start) * 1000
        _span.reset(token)
        current.spans.append(s)


@contextmanager
def trace(name: str, exporter=None, capture_content: bool = True, attributes: dict | None = None):
    """Start a trace with a root span called name. When it ends, it goes to the exporter."""
    t = Trace(name, capture_content=capture_content)
    token = _trace.set(t)
    try:
        with span(name, attributes) as root:
            t._root = root
            yield t
    finally:
        _trace.reset(token)
        if exporter:
            exporter.export(t)


def current_trace() -> Trace | None:
    return _trace.get()


# ------------------------------------------------------------------ automatic instrumentation

_instrumented = False


def instrument() -> None:
    """Wrap the slow library steps in spans, without editing them. Safe to call twice.

    The same idea as Day 26's stage_timer(), but permanent and recorded per request.
    OpenTelemetry's instrumentation packages do this for HTTP clients, databases and LLM SDKs.
    """
    global _instrumented
    if _instrumented:
        return
    from . import hybrid, rerank
    from .bm25 import BM25
    from .vectorstore import ChromaStore

    def wrap(owner, name, span_name, describe):
        original = getattr(owner, name)

        def wrapper(*args, **kwargs):
            if _trace.get() is None:
                return original(*args, **kwargs)
            with span(span_name) as s:
                result = original(*args, **kwargs)
                s.set(describe(args, result))
                return result

        setattr(owner, name, wrapper)

    wrap(hybrid, "embed", "embed", lambda a, r: {"texts": len(a[0])})
    wrap(ChromaStore, "query", "vector search", lambda a, r: {"k": a[2]})
    wrap(BM25, "search", "bm25 search", lambda a, r: {"k": a[2], "results": len(r)})
    wrap(rerank, "rerank_scores", "rerank",
         lambda a, r: {"candidates": len(a[1]), "best_score": round(max(r), 3) if r else None})
    _instrumented = True


# ------------------------------------------------------------------ exporting and reading


class JsonlExporter:
    """One trace per line. sample < 1 keeps that share of traces, plus every trace with an
    error and every trace slower than slow_ms: the ones you'll want to look at (tail sampling)."""

    def __init__(self, path: Path, sample: float = 1.0, slow_ms: float = 5000):
        self.path, self.sample, self.slow_ms = Path(path), sample, slow_ms
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.written = self.dropped = 0

    def export(self, t: Trace) -> None:
        data = t.to_dict()
        keep = random.random() < self.sample or data["status"] == "error" or data["duration_ms"] > self.slow_ms
        if not keep:
            self.dropped += 1
            return
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=False, default=str) + "\n")
        self.written += 1


def load_traces(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def record_feedback(path: Path, trace_id: str, rating: str, comment: str = "") -> None:
    """rating: "good" or "bad". Feedback is only useful if you can find the trace it's about."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"trace_id": trace_id, "rating": rating, "comment": comment,
                            "time": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                           ensure_ascii=False) + "\n")


def percentile(values: list[float], p: float) -> float:
    """The value below which p% of values fall (nearest rank)."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(p / 100 * len(ordered) + 0.5) - 1))] if ordered else 0.0


# ------------------------------------------------------------------ reading a trace


def _note(s: dict) -> str:
    """The attributes worth showing next to a span in the waterfall."""
    a = s["attributes"]
    if s["status"] == "error":
        return "❌ " + s["error"][:70]
    parts = []
    if "retrieval.top_relevance" in a and a["retrieval.top_relevance"] is not None:
        parts.append(f"best rerank score {a['retrieval.top_relevance']:.2f}")
    if "retrieval.sources" in a:
        parts.append(f"{len(a['retrieval.sources'])} sources")
    if a.get("gate.refused"):
        parts.append("refused by the gate")
    if "candidates" in a:
        parts.append(f"{a['candidates']} candidates")
    if "gen_ai.usage.input_tokens" in a:
        parts.append(f"{a['gen_ai.usage.input_tokens']} in / {a.get('gen_ai.usage.output_tokens')} out tokens")
    if "check.problems" in a:
        n = len(a["check.problems"])
        parts.append(f"{n} check problem{'s' if n > 1 else ''}" if n else "checks passed")
    if a.get("cache.hit"):
        parts.append(f"cache hit ({a['cache.hit']})")
    return " · ".join(parts)


def ms(value: float) -> str:
    return f"{value:,.1f} ms" if value < 10 else f"{value:,.0f} ms"


def waterfall(t: dict | Trace, width: int = 30) -> str:
    """Nested spans with a bar showing when each one ran, like a tracing UI's timeline."""
    data = t.to_dict() if isinstance(t, Trace) else t
    total = max(data["duration_ms"], 1e-9)
    children: dict[str | None, list[dict]] = {}
    for s in data["spans"]:
        children.setdefault(s["parent_id"], []).append(s)
    lines = [f"trace {data['trace_id'][:12]}… · {ms(data['duration_ms'])} · {data['status']}"]

    def walk(parent_id, depth):
        for s in children.get(parent_id, []):
            begin = int(s["start_ms"] / total * width)
            length = max(1, round(s["duration_ms"] / total * width))
            bar = (" " * begin + "█" * length)[:width].ljust(width)
            lines.append(f"   {'  ' * depth + s['name']:<22}{bar} {ms(s['duration_ms']):>10}   {_note(s)}".rstrip())
            walk(s["span_id"], depth + 1)

    walk(None, 0)
    return "\n".join(lines)
