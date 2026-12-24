"""Parent-document retrieval: search small chunks, return their parent (Day 13).

The chunk-size dilemma from Day 6:
- small chunks match questions precisely, but often lack the surrounding facts
- big chunks contain the whole story, but their embedding is a blurry average

So use both. Index small "children" (chunker children-200-of-sections), each
with meta["parent"] pointing at the section it was cut from. Search the
children, then replace each hit by its parent section, without duplicates.

ParentStore has the same sync(), search() and search_many() as the other
stores. Put it OUTSIDE the reranker, so the reranker scores the short children
(it reads at most 512 tokens) and the LLM gets the full parents:

    ParentStore(RerankStore(HybridStore(ChromaStore("children-200-of-sections"))))
"""

from . import config
from .chunkers import CHUNKERS, parent_id

FETCH_FACTOR = 5  # children fetched per parent wanted: several children often share one parent


class ParentStore:
    def __init__(self, base, parent_chunker: str = "sections"):
        self.base, self.parent_chunker = base, parent_chunker
        self.parents: dict = {}
        self.explain: list[list[dict]] = []

    @property
    def mode(self) -> str:
        return f"{getattr(self.base, 'mode', 'vector')} → parents"

    def sync(self, documents, quiet: bool = False) -> dict:
        stats = self.base.sync(documents, quiet)
        self.parents = {}
        for doc in documents:
            for n, parent in enumerate(CHUNKERS[self.parent_chunker](doc)):
                parent.meta = {k: doc.metadata[k] for k in ("type", "department", "status", "updated")
                               if k in doc.metadata}
                self.parents[parent_id(parent.source, n)] = parent
        return stats

    def count(self) -> int:
        return len(self.parents)

    def search(self, question: str, k: int = config.TOP_K, where: dict | None = None):
        return self.search_many([question], k, where)[0]

    def search_many(self, questions: list[str], k: int = config.TOP_K, where: dict | None = None):
        """Top-k parents per question, in the order their best child was found.

        The score is the best child's score: the parent itself was never compared
        with the question.
        """
        results, self.explain = [], []
        all_hits = self.base.search_many(questions, k * FETCH_FACTOR, where)
        base_explain = getattr(self.base, "explain", None) or [[{}] * len(h) for h in all_hits]
        for hits, base_infos in zip(all_hits, base_explain):
            seen, top, info = set(), [], []
            for rank, (child, score) in enumerate(hits, start=1):
                pid = child.meta.get("parent")
                if pid in seen or pid not in self.parents:
                    continue
                seen.add(pid)
                top.append((self.parents[pid], score))
                info.append({**base_infos[rank - 1], "child_rank": rank, "child": child.text})  # keeps "rerank" (Day 15)
                if len(top) == k:
                    break
            results.append(top)
            self.explain.append(info)
        return results
