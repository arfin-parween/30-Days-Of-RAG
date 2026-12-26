"""Ask My Docs inside LangChain and LlamaIndex, and the other way round (Day 22).

Frameworks are glue: loaders, splitters, vector stores, retrievers, prompts and LLM
clients behind common interfaces. This module connects them to Ask My Docs in both
directions, so you can use a framework for what it's good at and keep the parts
you've measured:

    LangChainEmbeddings   our embedding model (Day 3) as a LangChain Embeddings
    LlamaIndexEmbedding   the same, as a LlamaIndex BaseEmbedding
    to_langchain()        our Documents -> LangChain Documents, metadata kept
    to_llamaindex()       our Documents -> LlamaIndex Documents, metadata kept
    LangChainRetriever    the Ask My Docs retriever (hybrid + rerank -> parents) as a LangChain retriever
    LlamaIndexRetriever   the same, as a LlamaIndex retriever
    AsIndex               a LangChain vector store or a LlamaIndex index, back as an Ask My Docs
                          index (search -> [(Chunk, score)]), so the scorecard (Day 21) can measure it

Both frameworks are optional: pip install -r 22_Day_RAG_with_LangChain_and_LlamaIndex/requirements.txt
"""

from typing import Any

from langchain_core.documents import Document as LCDocument
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever as LCBaseRetriever
from llama_index.core import Document as LIDocument
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.retrievers import BaseRetriever as LIBaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

from . import config
from .chunkers import SECTION, Chunk
from .embeddings import embed, normalize
from .metadata import CURRENT_ONLY

KEEP = ("source", "type", "department", "status", "updated")  # metadata worth carrying across


def _vectors(texts: list[str]) -> list[list[float]]:
    return normalize(embed(texts)).tolist()


# ------------------------------------------------------------------ our parts, framework-shaped


class LangChainEmbeddings(Embeddings):
    """BAAI/bge-small-en-v1.5 (or your EMBED_BASE_URL model), as LangChain expects it."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return _vectors(texts)

    def embed_query(self, text: str) -> list[float]:
        return _vectors([text])[0]


class LlamaIndexEmbedding(BaseEmbedding):
    """The same model, as LlamaIndex expects it (it would default to OpenAI's API otherwise)."""

    model_name: str = config.EMBED_MODEL

    def _get_query_embedding(self, query: str) -> list[float]:
        return _vectors([query])[0]

    def _get_text_embedding(self, text: str) -> list[float]:
        return _vectors([text])[0]

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return _vectors(texts)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)


def to_langchain(documents) -> list[LCDocument]:
    return [LCDocument(page_content=d.text, metadata={k: d.metadata[k] for k in KEEP if k in d.metadata})
            for d in documents]


def to_llamaindex(documents) -> list[LIDocument]:
    return [LIDocument(text=d.text, id_=d.metadata["source"],
                       metadata={k: d.metadata[k] for k in KEEP if k in d.metadata})
            for d in documents]


def _metadata(chunk: Chunk, score: float) -> dict:
    return {"source": chunk.source, "title": chunk.title, "label": chunk.label(), "score": score,
            "pages": chunk.pages, **chunk.meta}


class LangChainRetriever(LCBaseRetriever):
    """The Ask My Docs retriever, usable anywhere LangChain takes a retriever (chains, agents, tools)."""

    index: Any
    k: int = config.TOP_K
    where: dict | None = CURRENT_ONLY

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> list[LCDocument]:
        hits = self.index.search(query, self.k, where=self.where)
        return [LCDocument(page_content=chunk.text, metadata=_metadata(chunk, score)) for chunk, score in hits]


class LlamaIndexRetriever(LIBaseRetriever):
    """The Ask My Docs retriever, usable anywhere LlamaIndex takes a retriever (query engines, agents)."""

    def __init__(self, index, k: int = config.TOP_K, where: dict | None = CURRENT_ONLY):
        super().__init__()
        self.index, self.k, self.where = index, k, where

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        hits = self.index.search(query_bundle.query_str, self.k, where=self.where)
        return [NodeWithScore(node=TextNode(text=chunk.text, metadata=_metadata(chunk, score)), score=score)
                for chunk, score in hits]


# ------------------------------------------------------------------ framework parts, Ask-My-Docs-shaped


def section_at(text: str, start: int | None) -> str:
    """The "## " heading above a position in a document: frameworks don't keep sections."""
    if start is None or start < 0:
        return ""
    headings = [m.group(1).strip() for m in SECTION.finditer(text) if m.start() <= start]
    return headings[-1] if headings else ""


class AsIndex:
    """A framework retriever behind the Ask My Docs interface: search(question, k) -> [(Chunk, score)].

    `where` is accepted and ignored: archived documents are never loaded here, so
    CURRENT_ONLY would change nothing.
    """

    def __init__(self, search_fn, documents, mode: str):
        self._search, self.mode, self.explain = search_fn, mode, None
        self.texts = {d.metadata["source"]: d.text for d in documents}

    @classmethod
    def from_langchain(cls, vectorstore, documents, mode: str = "LangChain"):
        def search(question, k):
            return [(doc.page_content, doc.metadata, doc.metadata.get("start_index"), score)
                    for doc, score in vectorstore.similarity_search_with_score(question, k=k)]
        return cls(search, documents, mode)

    @classmethod
    def from_llamaindex(cls, index, documents, mode: str = "LlamaIndex"):
        def search(question, k):
            nodes = index.as_retriever(similarity_top_k=k).retrieve(question)
            return [(n.node.get_content(), n.node.metadata, n.node.start_char_idx, n.score) for n in nodes]
        return cls(search, documents, mode)

    def search(self, question: str, k: int = config.TOP_K, where: dict | None = None):
        hits = []
        for text, meta, start, score in self._search(question, k):
            source = meta.get("source", "")
            title = meta.get("title") or section_at(self.texts.get(source, ""), start)
            hits.append((Chunk(source, title, text, meta=dict(meta)), float(score or 0)))
        return hits

    def search_many(self, questions: list[str], k: int = config.TOP_K, where: dict | None = None):
        return [self.search(q, k) for q in questions]
