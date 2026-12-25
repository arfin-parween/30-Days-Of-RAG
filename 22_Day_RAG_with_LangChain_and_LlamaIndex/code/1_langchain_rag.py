"""Day 22, script 1: RAG in LangChain, the way most tutorials build it.

    documents -> RecursiveCharacterTextSplitter(1000, 200) -> InMemoryVectorStore -> retriever (k=4)
    chain = {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt | ChatOpenAI | StrOutputParser()

The documents come from our own loaders (Day 5), with the tables and image
descriptions of Days 19-20, so both pipelines read exactly the same text, and the
embeddings are our model (Day 3) wrapped as a LangChain Embeddings.

Run from the repo root:
    python 22_Day_RAG_with_LangChain_and_LlamaIndex/code/1_langchain_rag.py
    python 22_Day_RAG_with_LangChain_and_LlamaIndex/code/1_langchain_rag.py "Can I bring my dog to work?"
Without LLM_BASE_URL in .env the chain stops after retrieval.
"""

import sys

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter, TextSplitter

from ask_my_docs import config
from ask_my_docs.frameworks import LangChainEmbeddings, to_langchain
from ask_my_docs.scorecard import V2, load_documents

QUESTION = sys.argv[1] if len(sys.argv) > 1 else "How many vacation days do I get per year?"

# The prompt from LangChain's RAG tutorial, nearly word for word
PROMPT = ChatPromptTemplate.from_template(
    "You are an assistant for question-answering tasks. Use the following pieces of retrieved context "
    "to answer the question. If you don't know the answer, just say that you don't know. "
    "Use three sentences maximum and keep the answer concise.\n"
    "Question: {question}\nContext: {context}\nAnswer:")


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def main() -> None:
    docs = to_langchain(load_documents(V2))
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True)
    chunks = splitter.split_documents(docs)
    store = InMemoryVectorStore.from_documents(chunks, LangChainEmbeddings())
    retriever = store.as_retriever()
    print(f"\n{len(docs)} documents -> {len(chunks)} chunks (RecursiveCharacterTextSplitter, 1000 characters, "
          f"overlap 200) -> InMemoryVectorStore")
    defaults = TextSplitter.__init__.__defaults__
    print(f"   if you don't pass them: chunk_size={defaults[0]}, chunk_overlap={defaults[1]} (characters)")
    print(f"   retriever: {type(retriever).__name__}, search_type={retriever.search_type!r}, "
          f"search_kwargs={retriever.search_kwargs} -> k=4, the vector store's default\n")

    print(f"❓ {QUESTION}")
    for n, doc in enumerate(retriever.invoke(QUESTION), start=1):
        first = doc.page_content.replace("\n", " ")[:70]
        print(f"   [{n}] {doc.metadata['source']:<34} start {doc.metadata['start_index']:>6}  \"{first}…\"")

    print("\nThe chain (LCEL): {context: retriever | format_docs, question: RunnablePassthrough()}"
          " | prompt | ChatOpenAI | StrOutputParser()")
    if not config.LLM_BASE_URL:
        print("   No LLM_BASE_URL in .env: stopping after retrieval.")
        return
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY, model=config.LLM_MODEL, temperature=0)
    chain = {"context": retriever | format_docs, "question": RunnablePassthrough()} | PROMPT | llm | StrOutputParser()
    print(f"\n💬 {chain.invoke(QUESTION)}")


if __name__ == "__main__":
    main()
