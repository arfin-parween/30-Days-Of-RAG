"""Day 22, script 2: RAG in LlamaIndex, with its defaults.

    index = VectorStoreIndex.from_documents(documents)      # SentenceSplitter(1024 tokens, overlap 200)
    engine = index.as_query_engine()                        # top 2 chunks, "compact" synthesis
    engine.query("...")

Five lines is the famous part. This script shows what those lines decided for you:
the chunk size, the number of chunks, and the prompt your LLM gets.

The documents come from our loaders (with Days 19-20's tables and image descriptions),
and the embeddings are our model: LlamaIndex would call OpenAI's API by default.

Run from the repo root:
    python 22_Day_RAG_with_LangChain_and_LlamaIndex/code/2_llamaindex_rag.py
    python 22_Day_RAG_with_LangChain_and_LlamaIndex/code/2_llamaindex_rag.py "Can I bring my dog to work?"
Without LLM_BASE_URL in .env it stops after retrieval.
"""

import sys

from llama_index.core import VectorStoreIndex
from llama_index.core.llms import MockLLM
from llama_index.core.node_parser import SentenceSplitter

from ask_my_docs import config
from ask_my_docs.frameworks import LlamaIndexEmbedding, to_llamaindex
from ask_my_docs.scorecard import V2, load_documents

QUESTION = sys.argv[1] if len(sys.argv) > 1 else "How many vacation days do I get per year?"


def main() -> None:
    docs = to_llamaindex(load_documents(V2))
    splitter = SentenceSplitter()  # the default LlamaIndex uses when you don't pass one
    index = VectorStoreIndex.from_documents(docs, embed_model=LlamaIndexEmbedding(), transformations=[splitter])
    nodes = list(index.docstore.docs.values())
    print(f"\n{len(docs)} documents -> {len(nodes)} nodes (SentenceSplitter: chunk_size={splitter.chunk_size} "
          f"tokens, chunk_overlap={splitter.chunk_overlap}) -> VectorStoreIndex in memory")
    retriever = index.as_retriever()
    print(f"   retriever: {type(retriever).__name__}, similarity_top_k={retriever._similarity_top_k}\n")

    print(f"❓ {QUESTION}")
    for n, hit in enumerate(retriever.retrieve(QUESTION), start=1):
        first = hit.node.get_content().replace("\n", " ")[:70]
        print(f"   [{n}] {hit.score:.3f} {hit.node.metadata['source']:<34} \"{first}…\"")

    # What the query engine sends to the LLM, if you don't change it
    engine = index.as_query_engine(llm=MockLLM())
    prompts = engine.get_prompts()
    print(f"\nThe query engine's prompts: {', '.join(prompts)}")
    template = prompts["response_synthesizer:text_qa_template"]
    print("text_qa_template, for a completion model:\n")
    print("   " + template.default_template.get_template().replace("\n", "\n   "))
    print("\ntext_qa_template, for a chat model (most models today), the system message:\n")
    chat = next(t for condition, t in template.conditionals)  # chosen when is_chat_model(llm)
    print("   " + chat.message_templates[0].content.replace("\n", "\n   "))
    print("   (then the user message above)")

    if not config.LLM_BASE_URL:
        print("\nNo LLM_BASE_URL in .env: stopping after retrieval.")
        return
    from llama_index.llms.openai_like import OpenAILike

    llm = OpenAILike(api_base=config.LLM_BASE_URL, api_key=config.LLM_API_KEY, model=config.LLM_MODEL,
                     is_chat_model=True, temperature=0)
    response = index.as_query_engine(llm=llm).query(QUESTION)
    print(f"\n💬 {response}")
    print("   sources: " + ", ".join(n.node.metadata["source"] for n in response.source_nodes))


if __name__ == "__main__":
    main()
