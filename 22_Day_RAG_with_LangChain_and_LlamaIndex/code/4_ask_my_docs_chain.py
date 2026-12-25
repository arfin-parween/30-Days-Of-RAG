"""Day 22, script 4: Ask My Docs v2.1 as a LangChain chain.

The framework does the plumbing; every part that was measured stays ours:

    retrieve   frameworks.LangChainRetriever: hybrid + rerank -> parents   (Days 10-13)
    augment    numbered sources and prompt v3                             (Days 15-16)
    generate   ChatOpenAI, any OpenAI-compatible server                    (Day 1)
    verify     quotes, numbers and citations checked by code               (Days 15-16)

    chain = retrieve | augment | generate | verify      # each step a Runnable

Because it's a Runnable, the chain gets LangChain's extras for free: .batch() for
many questions, .stream(), callbacks and tracing (Day 27).

Run from the repo root:
    python 22_Day_RAG_with_LangChain_and_LlamaIndex/code/4_ask_my_docs_chain.py
Without LLM_BASE_URL in .env it shows the sources only.
"""

from operator import itemgetter

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from ask_my_docs import __version__, config
from ask_my_docs.chunkers import Chunk
from ask_my_docs.citations import check_citations, parse_evidence, strip_citations
from ask_my_docs.frameworks import LangChainRetriever
from ask_my_docs.grounding import check
from ask_my_docs.prompt import PROMPTS, build_context, build_prompt, parse_reply
from ask_my_docs.scorecard import V2, build_index, load_documents


def to_hits(docs) -> list[tuple[Chunk, float]]:
    """LangChain Documents back into Ask My Docs hits, for our context builder and checks."""
    return [(Chunk(d.metadata["source"], d.metadata["title"], d.page_content,
                   tuple(d.metadata["pages"]) if d.metadata.get("pages") else None), d.metadata["score"])
            for d in docs]


def augment(x: dict) -> dict:
    context = build_context(x["hits"], numbered=True)
    messages = [SystemMessage(PROMPTS["v3"]), HumanMessage(build_prompt(context, x["question"]))]
    return {**x, "context": context, "messages": messages}


def verify(x: dict) -> dict:
    text, quotes = parse_reply(x["raw"])
    return {**x, "answer": text,
            "check": check(strip_citations(text), quotes, x["context"], x["question"]),
            "citations": check_citations(text, parse_evidence(x["raw"]), x["hits"])}


def main() -> None:
    documents = load_documents(V2)
    retriever = LangChainRetriever(index=build_index(V2, documents))
    retrieve = RunnableLambda(lambda q: {"question": q, "hits": to_hits(retriever.invoke(q))})
    llm = None
    if config.LLM_BASE_URL:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY, model=config.LLM_MODEL,
                         temperature=0)
        generate = RunnablePassthrough.assign(raw=itemgetter("messages") | llm | StrOutputParser())
        chain = retrieve | RunnableLambda(augment) | generate | RunnableLambda(verify)
    else:
        chain = retrieve

    print(f"\n📚 Ask My Docs v{__version__} as a LangChain chain · {len(documents)} documents · "
          + (f"{config.LLM_MODEL}" if llm else "no LLM_BASE_URL: sources only"))
    print("   chain: retrieve | augment | generate | verify" if llm else "   chain: retrieve")
    print("Type a question, or :quit to exit.\n")
    while True:
        try:
            question = input("❓ ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question in (":quit", ":q"):
            break
        if not question:
            continue
        result = chain.invoke(question)
        print("   sources:")
        for n, (chunk, score) in enumerate(result["hits"], start=1):
            print(f"  [{n}] {score:.3f} {chunk.label()}")
        if not llm:
            print()
            continue
        print(f"\n💬 {result['answer']}\n")
        c, citations = result["check"], result["citations"]
        print(f"   {'✅' if c.ok else '⚠️ '} {c.summary()}")
        if citations.ok and not c.refused:
            print("   ✅ citations check out")
        for problem in citations.problems():
            print(f"   ⚠️  {problem}")
        print()
    print("Bye!")


if __name__ == "__main__":
    main()
