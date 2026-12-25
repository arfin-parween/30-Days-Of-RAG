"""Day 22, script 3: framework defaults against Ask My Docs v2, on the Day 21 scorecard.

Five retrievers, the same eight documents, the same checks (retrieval, conversations,
tables, images: everything in the scorecard that's about finding the right text):

    LangChain tutorial      RecursiveCharacterTextSplitter(1000, 200) + vectors
    LlamaIndex defaults     SentenceSplitter(1024 tokens, 200) + vectors
    LangChain + v2          the Ask My Docs retriever inside LangChain (frameworks.LangChainRetriever)
    LlamaIndex + v2         the same inside LlamaIndex (frameworks.LlamaIndexRetriever)
    Ask My Docs v2          hybrid + rerank -> parents, called directly (Day 21)

Every retriever returns 3 results here, as Ask My Docs does. (LangChain's default is 4,
LlamaIndex's is 2.) No LLM needed.

Run from the repo root:
    python 22_Day_RAG_with_LangChain_and_LlamaIndex/code/3_frameworks_vs_ask_my_docs.py
"""

import json

from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from llama_index.core import VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import QueryBundle

from ask_my_docs import config
from ask_my_docs.frameworks import (AsIndex, LangChainEmbeddings, LangChainRetriever, LlamaIndexEmbedding,
                                    LlamaIndexRetriever, to_langchain, to_llamaindex)
from ask_my_docs.scorecard import (V2, Run, build_index, check_conversations, check_images, check_retrieval,
                                   check_tables, load_documents, table)


def langchain_tutorial(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True)
    store = InMemoryVectorStore.from_documents(splitter.split_documents(to_langchain(documents)), LangChainEmbeddings())
    return AsIndex.from_langchain(store, documents, "LangChain tutorial")


def llamaindex_defaults(documents):
    index = VectorStoreIndex.from_documents(to_llamaindex(documents), embed_model=LlamaIndexEmbedding(),
                                            transformations=[SentenceSplitter()])
    return AsIndex.from_llamaindex(index, documents, "LlamaIndex defaults")


def langchain_with_v2(documents, v2):
    def search(question, k):
        docs = LangChainRetriever(index=v2, k=k).invoke(question)
        return [(d.page_content, d.metadata, None, d.metadata["score"]) for d in docs]
    return AsIndex(search, documents, "LangChain + v2")


def llamaindex_with_v2(documents, v2):
    def search(question, k):
        nodes = LlamaIndexRetriever(v2, k=k).retrieve(QueryBundle(question))
        return [(n.node.get_content(), n.node.metadata, None, n.score) for n in nodes]
    return AsIndex(search, documents, "LlamaIndex + v2")


def measure(index, documents) -> Run:
    metrics, info = check_retrieval(index, documents)
    metrics += check_conversations(index, documents, V2) + check_tables(index) + check_images(index, documents)
    return Run(V2, metrics, info)


def main() -> None:
    documents = load_documents(V2)
    v2 = build_index(V2, documents)
    setups = [("LC tutorial", langchain_tutorial(documents)), ("LI defaults", llamaindex_defaults(documents)),
              ("LC + v2", langchain_with_v2(documents, v2)), ("LI + v2", llamaindex_with_v2(documents, v2)),
              ("v2", v2)]
    print(f"\nThe same {len(documents)} documents and the Day 21 checks, 3 results per question, no LLM\n")
    runs = []
    for label, index in setups:
        print(f"   {label} …", flush=True)
        runs.append(measure(index, documents))
    print()
    print(table(runs, [label for label, _ in setups]))
    print(f"\n{'context sent to the LLM (characters, mean)':<52}"
          + "".join(f"{r.info['context characters (mean)']:>13,}" for r in runs))
    print(f"{'retrieval time (ms, median)':<52}" + "".join(f"{r.info['retrieval ms (median)']:>13,}" for r in runs))
    out = config.CACHE_DIR / "day22_frameworks.json"
    out.write_text(json.dumps({label: {"metrics": {m.key: [m.value, m.n] for m in r.metrics}, "info": r.info}
                               for (label, _), r in zip(setups, runs)}, indent=1), encoding="utf-8")
    print(f"\nSaved to {out.relative_to(config.REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
