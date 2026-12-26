"""Ask My Docs as an HTTP API (Day 29).

    create_app()    a FastAPI app: POST /search, /ask and /feedback; GET /health and /ready;
                    interactive docs at /docs
    Settings        everything the API reads from environment variables
    warm_up()       download the models and build the index ahead of time (in a container image)

Everything the course built is behind it: v2's retrieval (Days 10-13), prompt v3 with checked
citations (Days 15-16), the answer cache (Day 26), one trace per request (Day 27), and access
control, quarantine and output checks (Day 28). A bearer token identifies the user.

Start it with 1_serve.py, or:  uvicorn ask_my_docs.api:create_app --factory
"""

import logging
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from openai import APIError
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import __version__, config
from .cache import AnswerCache, fingerprint
from .grounding import relevance
from .metadata import CURRENT_ONLY, combine
from .pipeline import answer
from .security import USERS, OutputCheck, access_filter, check_output, scan
from .tracing import TRACES_DIR, JsonlExporter, current_trace, instrument, record_feedback, span, trace

log = logging.getLogger("ask_my_docs.api")
DEV_TOKENS = "dev-token-employee:employee,dev-token-engineer:engineer,dev-token-hr:hr"


# ------------------------------------------------------------------ settings, from the environment


@dataclass
class Settings:
    """Twelve-factor style: the same image runs anywhere; only the environment changes."""
    tokens: dict[str, str]                   # bearer token -> user
    security_docs: bool = False              # also serve data/security/ (Day 28)
    cache: bool = True                       # the answer cache (Day 26)
    trace_sample: float = 1.0                # share of traces written (errors and slow ones always)
    dev_tokens: bool = False                 # True when ASK_MY_DOCS_TOKENS isn't set
    project: str = ""                        # a project folder (Day 30) instead of the course documents

    @classmethod
    def from_env(cls) -> "Settings":
        raw = os.getenv("ASK_MY_DOCS_TOKENS", "")
        tokens = {}
        for pair in (raw or DEV_TOKENS).split(","):
            token, _, user = pair.strip().partition(":")
            if user not in USERS or len(token) < 8:
                raise ValueError(f"ASK_MY_DOCS_TOKENS: {pair.strip()!r} needs a token of 8+ characters and a user "
                                 f"from {', '.join(USERS)}")
            tokens[token] = user
        return cls(tokens=tokens,
                   security_docs=os.getenv("ASK_MY_DOCS_SECURITY_DOCS", "0") == "1",
                   cache=os.getenv("ASK_MY_DOCS_CACHE", "1") == "1",
                   trace_sample=float(os.getenv("ASK_MY_DOCS_TRACE_SAMPLE", "1")),
                   project=os.getenv("ASK_MY_DOCS_PROJECT", ""),
                   dev_tokens=not raw)

    @property
    def index_name(self) -> str:
        return "api-security" if self.security_docs else "api"


# ------------------------------------------------------------------ loading, once per process


def load(settings: Settings):
    """Documents (with access groups, flagged paragraphs quarantined) and v2's index."""
    if settings.project:  # Day 30: your own documents
        from .project import Project
        from .rerank import cross_encoder
        project = Project.open(Path(settings.project))
        documents, findings = project.load()
        index = project.index(documents)
        cross_encoder()
        return documents, findings, index
    from .rerank import cross_encoder
    from .scorecard import V2, load_documents
    from .security import attach_access, build_index, load_security_documents, quarantine

    documents = load_documents(V2) + (load_security_documents() if settings.security_docs else [])
    documents, findings = quarantine(attach_access(documents))
    index = build_index(documents, settings.index_name)
    cross_encoder()  # load the reranker now, not on the first request
    index.search("warm up", 1, where=CURRENT_ONLY)
    return documents, findings, index


def warm_up(settings: Settings | None = None) -> None:
    """Download the models and build the index. Run it while building a container image,
    so a new container starts in seconds instead of downloading and embedding first."""
    documents, findings, index = load(settings or Settings.from_env())
    print(f"warm: {len(documents)} documents, {index.count()} chunks, {len(findings)} quarantined findings")


@dataclass
class State:
    settings: Settings
    ready: threading.Event = field(default_factory=threading.Event)
    error: str = ""
    documents: list = field(default_factory=list)
    findings: list = field(default_factory=list)
    index: object = None
    version: str = ""
    answers: AnswerCache | None = None
    exporter: JsonlExporter | None = None
    # The pipeline keeps the last search's details on the index (explain, rerank_seconds), so two
    # searches at the same time would mix them up. One search at a time per process; the LLM call,
    # the slow part, runs outside the lock. More throughput = more processes (workers).
    search_lock: threading.Lock = field(default_factory=threading.Lock)
    started: float = field(default_factory=time.time)


class Retrieved:
    """One search's results, frozen, so answer() reads them instead of searching again.
    The search runs under the lock; answer() and its LLM call don't have to."""

    def __init__(self, hits, explain, mode):
        self.hits, self.explain, self.mode = hits, explain, mode

    def search(self, question, k=config.TOP_K, where=None):
        return self.hits


# ------------------------------------------------------------------ request and response bodies


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000, examples=["Can I bring my dog to the office?"])
    k: int = Field(default=config.TOP_K, ge=1, le=10, description="how many sections")


class Source(BaseModel):
    n: int
    label: str
    source: str
    section: str
    score: float = Field(description="cosine similarity of the best child chunk; the order comes from the reranker")


class SearchResponse(BaseModel):
    question: str
    user: str
    sources: list[Source]
    top_relevance: float | None = Field(description="the reranker's score for the first source (Day 15)")
    retrieve_ms: float
    trace_id: str


class AskResponse(BaseModel):
    question: str
    user: str
    answer: str
    refused: bool
    cached: str | None = Field(description="'exact' when the answer came from the cache")
    sources: list[Source]
    cited: list[int]
    problems: list[str] = Field(description="what the Day 15-16 checks found wrong with the answer")
    removed: list[str] = Field(description="what the Day 28 output check removed from the answer")
    flags: list[str] = Field(description="injection rules the question matched (logged, not blocked)")
    retrieve_ms: float
    generate_ms: float
    input_tokens: int | None
    trace_id: str


class FeedbackRequest(BaseModel):
    trace_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    rating: Literal["good", "bad"]
    comment: str = Field(default="", max_length=1000)


# ------------------------------------------------------------------ the app


def create_app(settings: Settings | None = None, background: bool = True) -> FastAPI:
    """background=True: start answering /health at once and load in a thread (/ready says when
    it's done). background=False: load before serving anything (tests)."""
    settings = settings or Settings.from_env()
    state = State(settings)
    instrument()

    def load_into_state():
        try:
            state.documents, state.findings, state.index = load(settings)
            state.version = fingerprint(state.documents)
            state.answers = AnswerCache() if settings.cache else None
            state.exporter = JsonlExporter(TRACES_DIR / "api.jsonl", sample=settings.trace_sample)
            state.ready.set()
            log.info("ready: %d documents, %d chunks, %d findings quarantined",
                     len(state.documents), state.index.count(), len(state.findings))
        except Exception as error:  # noqa: BLE001  (reported by /ready, never hidden)
            state.error = f"{type(error).__name__}: {error}"
            log.exception("loading failed")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.dev_tokens:
            log.warning("ASK_MY_DOCS_TOKENS is not set: using the development tokens. Never do this in production.")
        if background:
            threading.Thread(target=load_into_state, daemon=True).start()
        else:
            load_into_state()
        yield

    app = FastAPI(title="Ask My Docs", version=__version__, lifespan=lifespan,
                  description="Questions about Zentrova's documents, answered with citations. 30 Days of RAG, Day 29.")
    app.state.ask_my_docs = state

    def user_from_token(authorization: str | None = Header(default=None)) -> str:
        scheme, _, token = (authorization or "").partition(" ")
        token = token.strip() if scheme.lower() == "bearer" else ""
        # compare_digest takes the same time whether the first character or the last one differs
        user = next((u for t, u in settings.tokens.items() if secrets.compare_digest(t, token)), None)
        if not token or user is None:
            raise HTTPException(401, "missing or unknown token", headers={"WWW-Authenticate": "Bearer"})
        return user

    def ready_state() -> State:
        if not state.ready.is_set():
            raise HTTPException(503, state.error or "starting: loading the documents and models",
                                headers={"Retry-After": "5"})
        return state

    def search(question: str, k: int, user: str) -> tuple[Retrieved, dict, float]:
        where = combine(CURRENT_ONLY, access_filter(user))
        waited = time.perf_counter()
        with span("search") as s, state.search_lock:
            s.set({"lock_wait_ms": round((time.perf_counter() - waited) * 1000, 2)})
            start = time.perf_counter()
            hits = state.index.search(question, k, where=where)
            frozen = Retrieved(hits, [list(state.index.explain[0])] if state.index.explain else [], state.index.mode)
            took = (time.perf_counter() - start) * 1000
        return frozen, where, took

    def sources(hits) -> list[Source]:
        return [Source(n=n, label=chunk.label(), source=chunk.source, section=chunk.title, score=round(score, 4))
                for n, (chunk, score) in enumerate(hits, start=1)]

    @app.get("/health", tags=["operations"])
    def health():
        """Liveness: the process is up. Doesn't wait for the index."""
        return {"status": "ok", "version": __version__, "uptime_s": round(time.time() - state.started)}

    @app.get("/ready", tags=["operations"])
    def ready():
        """Readiness: documents loaded and index open. Send traffic only when this says 200."""
        if not state.ready.is_set():
            return JSONResponse({"ready": False, "error": state.error or None}, status_code=503)
        return {"ready": True, "documents": len(state.documents), "chunks": state.index.count(),
                "quarantined": sum(not f.rule.startswith("kept: ") for f in state.findings),  # kept: trusted sources (Day 30) "llm_model": config.LLM_MODEL,
                "dev_tokens": settings.dev_tokens}

    @app.post("/search", response_model=SearchResponse, tags=["ask my docs"])
    def search_endpoint(body: SearchRequest, response: Response, user: str = Depends(user_from_token)):
        """Retrieval only: the sections the user may read that best match the question. No LLM."""
        ready_state()
        with trace("search", state.exporter, attributes={"user": user, "app.version": __version__}) as t:
            t.root.content("question", body.question)
            frozen, _, took = search(body.question, body.k, user)
        response.headers["X-Trace-Id"] = t.trace_id
        score = relevance(frozen)
        return SearchResponse(question=body.question, user=user, sources=sources(frozen.hits),
                              top_relevance=None if score is None else round(score, 3),
                              retrieve_ms=round(took, 1), trace_id=t.trace_id)

    @app.post("/ask", response_model=AskResponse, tags=["ask my docs"])
    def ask(body: SearchRequest, response: Response, user: str = Depends(user_from_token)):
        """An answer from the documents the user may read, with citations and checks."""
        ready_state()
        with trace("ask", state.exporter, attributes={"user": user, "app.version": __version__}) as t:
            t.root.content("question", body.question)
            flags = sorted({f.rule for f in scan(body.question)})
            where = combine(CURRENT_ONLY, access_filter(user))
            scope = (where, config.PROMPT, body.k, config.LLM_MODEL, state.version)
            cached = state.answers.get(body.question, scope) if state.answers else None
            took = 0.0
            if cached:
                result, how = cached
                t.root.set({"cache.hit": how})
            else:
                how = None
                frozen, where, took = search(body.question, body.k, user)
                try:
                    result = answer(body.question, frozen, body.k, where=where)
                except SystemExit as error:  # the LLM client gives up: a 503, not a dead server
                    raise HTTPException(503, {"error": f"the LLM is unavailable: {error}",
                                              "trace_id": current_trace().trace_id}) from None
                except APIError as error:  # the LLM answered with an error: rate limit, bad key, overload
                    raise HTTPException(502, {"error": f"the LLM returned an error: {type(error).__name__}",
                                              "trace_id": current_trace().trace_id}) from None
                if state.answers and not result.refused_early:
                    state.answers.put(body.question, scope, result)
            guard = OutputCheck([], result.text) if result.refused_early else check_output(result.text, result.context)
            problems = []
            if not result.refused_early:
                problems += [f"quote not in the sources: {q}" for q in result.check.missing_quotes]
                problems += [f"number not in the sources: {n}" for n in result.check.unsupported_numbers]
                problems += result.citations.problems() if result.citations else []
            t.root.content("answer", guard.safe_text)
            t.root.set({"security.flags": flags, "security.removed": guard.problems})
        response.headers["X-Trace-Id"] = t.trace_id
        return AskResponse(
            question=body.question, user=user, answer=guard.safe_text,
            refused=bool(result.refused_early or (result.check and result.check.refused)), cached=how,
            sources=sources(result.hits), cited=result.citations.cited if result.citations else [],
            problems=problems, removed=guard.problems, flags=flags,
            retrieve_ms=round(took, 1), generate_ms=0.0 if how else round(result.generate_s * 1000, 1),
            input_tokens=None if how else result.usage.get("prompt_tokens"), trace_id=t.trace_id)

    @app.post("/feedback", tags=["ask my docs"])
    def feedback(body: FeedbackRequest, user: str = Depends(user_from_token)):
        """A thumbs up or down for an answer, by its trace id (Day 27)."""
        record_feedback(TRACES_DIR / "feedback.jsonl", body.trace_id, body.rating, body.comment)
        return {"saved": True}

    return app
