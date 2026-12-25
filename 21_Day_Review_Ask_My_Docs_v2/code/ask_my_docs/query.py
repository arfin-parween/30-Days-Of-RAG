"""Transform the question before searching (Day 12).

Users type "vacation??" or "my laptop got stolen what now". Three ways to turn
that into something that searches well, each one LLM call before retrieval:

    rewrite   one clean, specific search query
    multi     the question + a few differently-worded variants, each searched,
              results fused with RRF
    hyde      "Hypothetical Document Embeddings": let the LLM write a fake answer
              passage and search with THAT, because a passage looks more like
              a chunk than a question does

LLM output is never trusted blindly: anything empty, too long or unparsable
falls back to the original question.

QueryStore has the same search() and search_many() as the other stores. Put it
OUTSIDE the reranker, so the reranker also reads the improved query:

    QueryStore(RerankStore(HybridStore(...)))       good: the reranker sees the rewrite
    RerankStore(QueryStore(HybridStore(...)))       the reranker sees the messy original

2_measure_strategies.py measures both orders.
"""

import re

from . import config
from .hybrid import rrf

STRATEGIES = ("none", "rewrite", "multi", "hyde")

REWRITE_PROMPT = """Rewrite the user's message as one clear, specific search query for a company's
internal documents (handbook, travel policy, IT help, engineering guide).
Keep every detail that matters (places, tools, numbers). Remove greetings and chit-chat.
Reply with the query only, on one line.

Message: {question}"""

MULTI_PROMPT = """Write {n} different search queries that would help answer the user's message
from a company's internal documents. Use different words and angles; keep the meaning.
Reply with one query per line and nothing else.

Message: {question}"""

HYDE_PROMPT = """Write a short paragraph (2 to 3 sentences) that could appear in a company's
internal documents and would answer the question below. Write it like a policy
or help page. It's fine to guess the details.

Question: {question}"""

MAX_QUERY_CHARS = 300


def _ask(prompt: str) -> str:
    from .llm import ask_with_usage

    reply, _ = ask_with_usage(prompt)
    return reply.strip()


def _clean_line(line: str) -> str:
    """Strip list markers and quotes: '2. "foo"' -> 'foo'."""
    return re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"\'').strip()


def rewrite(question: str) -> str:
    lines = [_clean_line(l) for l in _ask(REWRITE_PROMPT.format(question=question)).splitlines() if l.strip()]
    query = lines[0] if lines else ""
    return query if 0 < len(query) <= MAX_QUERY_CHARS else question


def variants(question: str, n: int = 3) -> list[str]:
    """The original question plus up to n LLM-written variants."""
    reply = _ask(MULTI_PROMPT.format(n=n, question=question))
    queries = [question]
    for line in reply.splitlines():
        query = _clean_line(line)
        if query and len(query) <= MAX_QUERY_CHARS and query.lower() not in (q.lower() for q in queries):
            queries.append(query)
    return queries[: n + 1]


def hyde(question: str) -> str:
    passage = _ask(HYDE_PROMPT.format(question=question))
    return passage if passage else question


def llm_queries(question: str, strategy: str) -> list[str]:
    """The search queries for one question, written by the LLM."""
    if strategy == "rewrite":
        return [rewrite(question)]
    if strategy == "multi":
        return variants(question)
    if strategy == "hyde":
        return [hyde(question)]
    return [question]


class QueryStore:
    def __init__(self, base, strategy: str = "none", generate=llm_queries):
        if strategy not in STRATEGIES:
            raise SystemExit(f"Unknown query strategy {strategy!r}. Choose from: {', '.join(STRATEGIES)}")
        self.base, self.strategy, self.generate = base, strategy, generate
        self.last_queries: list[list[str]] = []
        self.explain: list[list[dict]] = []

    @property
    def mode(self) -> str:
        base = getattr(self.base, "mode", "vector")
        return base if self.strategy == "none" else f"{self.strategy} → {base}"

    def sync(self, documents, quiet: bool = False) -> dict:
        return self.base.sync(documents, quiet)

    def count(self) -> int:
        return self.base.count()

    def search(self, question: str, k: int = config.TOP_K, where: dict | None = None):
        return self.search_many([question], k, where)[0]

    def search_many(self, questions: list[str], k: int = config.TOP_K, where: dict | None = None):
        results, self.last_queries, self.explain = [], [], []
        for question in questions:
            queries = self.generate(question, self.strategy) if self.strategy != "none" else [question]
            self.last_queries.append(queries)
            lists = self.base.search_many(queries, k, where)
            if len(lists) == 1:
                results.append(lists[0])
                self.explain.append((getattr(self.base, "explain", None) or [[{}] * len(lists[0])])[0])
                continue
            # Several queries: fuse their result lists with RRF, as on Day 10.
            chunks, best_rerank = {}, {}
            base_explain = getattr(self.base, "explain", None) or [[{}] * len(hits) for hits in lists]
            for hits, infos in zip(lists, base_explain):
                for (chunk, score), info in zip(hits, infos):
                    key = (chunk.source, chunk.text)
                    chunks.setdefault(key, (chunk, score))
                    if "rerank" in info:  # the best reranker score any of the queries gave it (Day 15)
                        best_rerank[key] = max(best_rerank.get(key, info["rerank"]), info["rerank"])
            fused = rrf([[(c.source, c.text) for c, _ in hits] for hits in lists])
            top = sorted(fused, key=lambda key: -fused[key])[:k]
            results.append([chunks[key] for key in top])
            self.explain.append([{"found_by": sum(key in {(c.source, c.text) for c, _ in hits} for hits in lists),
                                  "queries": len(lists),
                                  **({"rerank": best_rerank[key]} if key in best_rerank else {})}
                                 for key in top])
        return results
