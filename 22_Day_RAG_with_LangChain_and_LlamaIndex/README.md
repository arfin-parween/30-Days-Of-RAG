<div align="center">

# 30 Days of RAG: Day 22 · RAG with LangChain and LlamaIndex

[← Day 21](../21_Day_Review_Ask_My_Docs_v2/README.md) · [🏠 Home](../README.md) · [Day 23 →](../23_Day_GraphRAG_and_Knowledge_Graphs/README.md)

</div>

---

## 📔 Day 22

- [What you'll learn today](#what-youll-learn-today)
- [What a framework is](#what-a-framework-is)
- [LangChain, the tutorial way](#langchain-the-tutorial-way)
- [LlamaIndex in five lines](#llamaindex-in-five-lines)
- [What the defaults decided for you](#what-the-defaults-decided-for-you)
- [Measuring frameworks with the scorecard](#measuring-frameworks-with-the-scorecard)
- [Plugging in your own parts](#plugging-in-your-own-parts)
- [Ask My Docs v2.1 as a LangChain chain](#ask-my-docs-v21-as-a-langchain-chain)
- [When to use a framework](#when-to-use-a-framework)
- [Hands-on](#hands-on)
- [Exercises](#-exercises-day-22)
- [Recap](#recap)

## What you'll learn today

For three weeks you built RAG by hand, on purpose. Now you'll meet the two frameworks most RAG code is written in, **LangChain** and **LlamaIndex**, and you'll look at them the way only someone who has built the parts can: what they do, what they decide for you, and how they measure on the scorecard.

1. Build Ask My Docs the way most tutorials do, in **LangChain** and in **LlamaIndex**
2. Find the **defaults** hiding in those few lines: chunk sizes, top-k and prompts
3. Run both through the **Day 21 scorecard**, next to Ask My Docs v2
4. **Plug your own parts in** (embeddings, the whole v2 retriever) and see the scores become identical
5. Build **Ask My Docs v2.1 as a LangChain chain**: the framework for the plumbing, your measured parts for everything else

⏱️ Time: about 2 hours. New packages, for today only:

```bash
pip install -r 22_Day_RAG_with_LangChain_and_LlamaIndex/requirements.txt
```

That's `langchain-core`, `langchain-text-splitters`, `langchain-openai`, `llama-index-core` and `llama-index-llms-openai-like`. Both frameworks move fast. Everything here was tested with langchain-core 1.7.7 and llama-index-core 0.14.25; if a name has moved in your version, the docs will say where.

## What a framework is

A RAG framework is mostly **interfaces**: a standard shape for a document, a splitter, an embedding model, a vector store, a retriever, a prompt and an LLM, plus hundreds of ready-made implementations of each. Every part of Ask My Docs has a counterpart:

| Ask My Docs (day) | LangChain | LlamaIndex |
|-------------------|-----------|------------|
| `loaders.py` (5) | `PyPDFLoader`, `WebBaseLoader`, `DirectoryLoader` (langchain-community) | `SimpleDirectoryReader` |
| `chunkers.py` (6) | `RecursiveCharacterTextSplitter`, `MarkdownHeaderTextSplitter` | `SentenceSplitter`, `MarkdownNodeParser` |
| `embeddings.py` (3) | `Embeddings` | `BaseEmbedding` |
| `vectorstore.py` (8) | `InMemoryVectorStore`, `Chroma` (langchain-chroma) | `VectorStoreIndex` + a vector store |
| `metadata.py` (9) | `filter=` on the vector store | `MetadataFilters` |
| `hybrid.py` (10) | `EnsembleRetriever` + `BM25Retriever` | `QueryFusionRetriever` + a BM25 retriever |
| `rerank.py` (11) | `ContextualCompressionRetriever` + `CrossEncoderReranker` | `SentenceTransformerRerank` |
| `query.py` (12) | `MultiQueryRetriever` | `QueryFusionRetriever`, `HyDEQueryTransform` |
| `parents.py` (13) | `ParentDocumentRetriever` | `HierarchicalNodeParser` + `AutoMergingRetriever` |
| `prompt.py` (2, 15) | `ChatPromptTemplate` | `PromptTemplate` |
| `citations.py` (16) | `with_structured_output()` | `CitationQueryEngine` |
| `judge.py` (17) | evaluators in LangSmith | `FaithfulnessEvaluator`, `CorrectnessEvaluator` |
| `conversation.py` (18) | `create_history_aware_retriever` (langchain-classic) | `CondenseQuestionChatEngine` |
| `structured.py` (19) | `with_structured_output()` | `structured_predict()`, `output_cls=` |
| `llm.py` (1) | `ChatOpenAI` | `OpenAILike` |

Nothing on the right is magic: each is the same idea you built on the left, written by someone else. That cuts both ways. You get a lot for free, and you inherit someone else's choices, which you now know how to question.

## LangChain, the tutorial way

[`1_langchain_rag.py`](code/1_langchain_rag.py) builds RAG the way LangChain's own tutorial does: split into 1,000-character chunks with 200 characters of overlap, embed into an in-memory vector store, and compose a chain with **LCEL**, LangChain's pipe syntax:

```python
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True)
store = InMemoryVectorStore.from_documents(splitter.split_documents(docs), LangChainEmbeddings())
retriever = store.as_retriever()

chain = {"context": retriever | format_docs, "question": RunnablePassthrough()} | PROMPT | llm | StrOutputParser()
chain.invoke("How many vacation days do I get per year?")
```

Each `|` passes one step's output to the next. Every piece (retriever, prompt, LLM, parser) is a **Runnable**, with the same `.invoke()`, `.batch()` and `.stream()` methods. That's the same design decision as Ask My Docs' `sync`/`search` interface (Day 14), applied to everything.

Two things are ours, so that both pipelines read the same text: the documents come from our loaders (with the tables and image descriptions of Days 19–20), and the embeddings are our model, wrapped as a LangChain `Embeddings`.

```
8 documents -> 26 chunks (RecursiveCharacterTextSplitter, 1000 characters, overlap 200) -> InMemoryVectorStore
   if you don't pass them: chunk_size=4000, chunk_overlap=200 (characters)
   retriever: VectorStoreRetriever, search_type='similarity', search_kwargs={} -> k=4, the vector store's default

❓ How many vacation days do I get per year?
   [1] zentrova_handbook.md               start    827  "## Leave and Holidays  Full-time employees receive 27 days of paid ann…"
   [2] zentrova_travel_policy.pdf         start    783  "## Hotels Hotel costs are reimbursed up to 165 euros per night. In Ber…"
   [3] zentrova_handbook.md               start   1636  "## Equipment  New employees choose between a 14-inch or 16-inch laptop…"
   [4] zentrova_travel_policy.pdf         start   1553  "## Travel Insurance and Emergencies All employees are insured by Halva…"
```

The right chunk is first. The other three are what vector search alone finds for "days per year": hotels, equipment, insurance. That's Week 1 retrieval, because this *is* Week 1 retrieval: fixed-size chunks and cosine similarity.

## LlamaIndex in five lines

LlamaIndex is famous for this:

```python
index = VectorStoreIndex.from_documents(documents)
engine = index.as_query_engine()
engine.query("How many vacation days do I get per year?")
```

[`2_llamaindex_rag.py`](code/2_llamaindex_rag.py) runs exactly that (with our documents and embeddings: LlamaIndex would call OpenAI's embedding API by default), then prints what those lines decided:

```
8 documents -> 9 nodes (SentenceSplitter: chunk_size=1024 tokens, chunk_overlap=200) -> VectorStoreIndex in memory
   retriever: VectorIndexRetriever, similarity_top_k=2

❓ How many vacation days do I get per year?
   [1] 0.574 zentrova_handbook.md               "# Zentrova Labs Employee Handbook  Zentrova Labs is a fictional compan…"
   [2] 0.573 zentrova_travel_policy.pdf         "# Zentrova Labs Travel Policy Version 3.2. This policy applies to all …"
```

**Eight documents became nine nodes.** At 1,024 tokens, almost every Zentrova document fits in a single node, so the "chunks" are whole documents. The top two hits are the entire handbook and the entire travel policy. The answer is in there, somewhere among fifteen sections, and the LLM gets all of them. Your documents are probably longer than Zentrova's, but the lesson holds: **the default chunk size was chosen for someone else's documents.**

## What the defaults decided for you

Every number you tuned on Days 6, 11 and 15 has a default in these frameworks, and nobody tuned it for you:

| Decision | You chose (day) | LangChain default | LlamaIndex default |
|----------|-----------------|-------------------|--------------------|
| Chunk size | 200-char children, section parents (13) | 4,000 characters (tutorials pass 1,000) | 1,024 tokens |
| Overlap | none needed with parents (13) | 200 characters | 200 tokens |
| Results per question | 3 (7) | 4 | 2 |
| Search | hybrid + rerank (10, 11) | vectors only | vectors only |
| Prompt | v3: evidence, refusal, citations (15, 16) | whatever you write | below |

The prompt matters most. This is what LlamaIndex's query engine sends to a **chat model**, if you don't change it:

```
You are an expert Q&A system that is trusted around the world.
Always answer the query using the provided context information, and not prior knowledge.
Some rules to follow:
1. Never directly reference the given context in your answer.
2. Avoid statements like 'Based on the context, ...' or 'The context information ...' or anything along those lines.
```

followed by the context and `Given the context information and not prior knowledge, answer the query.`

Compare it with what you learned in Week 3:

- **There's no way to say "I don't know".** Day 15's first lesson: a prompt without a refusal rule gets answers anyway, made from near misses.
- **Rule 1 is the opposite of a citation.** "Never directly reference the given context" makes answers read smoothly and makes them impossible to verify (Day 16).
- **There's no evidence step**, so nothing for code to check (Day 15).

LangChain's tutorial prompt is better on the first point ("If you don't know the answer, just say that you don't know") and has nothing for the other two. Neither prompt is wrong for a demo. Both are wrong to ship without reading. **Always print the prompt your framework sends.** In LlamaIndex that's `engine.get_prompts()`; in LangChain you wrote it yourself, so read it again.

## Measuring frameworks with the scorecard

The Day 21 scorecard measures anything with a `search(question, k)` method. `frameworks.AsIndex` wraps a LangChain vector store or a LlamaIndex index in that interface, so [`3_frameworks_vs_ask_my_docs.py`](code/3_frameworks_vs_ask_my_docs.py) runs the scorecard's retrieval, conversation, table and image checks on five pipelines, with 3 results per question for all of them:

```
                                                      LC tutorial  LI defaults      LC + v2      LI + v2           v2
retrieval (Day 1-14)
   everyday questions: hit@1 ↑                         24/33  73%   18/33  55%   32/33  97%   32/33  97%   32/33  97%
   names and codes: hit@1 ↑                            14/16  88%    9/16  56%   16/16 100%   16/16 100%   16/16 100%
   messy questions: hit@1 ↑                             7/12  58%    3/12  25%   11/12  92%   11/12  92%   11/12  92%
   all 61: hit@3 ↑                                     54/61  89%   48/61  79%   60/61  98%   60/61  98%   60/61  98%
conversations (Day 18)
   follow-ups: hit@1 ↑                                 14/22  64%   16/22  73%   21/22  95%   21/22  95%   21/22  95%
   all messages: hit@1 ↑                               20/32  62%   23/32  72%   31/32  97%   31/32  97%   31/32  97%
tables (Day 19)
   lookups: answer in the top chunk ↑                  14/24  58%   19/24  79%   21/24  88%   21/24  88%   21/24  88%
   whole-table questions: complete table ↑               5/6  83%     6/6 100%     4/6  67%     4/6  67%     4/6  67%
images (Day 20)
   image's section first ↑                              8/16  50%    0/16   0%   14/16  88%   14/16  88%   14/16  88%
   answer in the context ↑                             15/16  94%   13/16  81%   16/16 100%   16/16 100%   16/16 100%

context sent to the LLM (characters, mean)                  2,366        6,822        2,760        2,760        2,760
retrieval time (ms, median)                                    10           11          333          289          296
```

<p align="center">
  <img src="images/frameworks_vs_ask_my_docs.png" alt="Two bar charts for five pipelines. Right section first on 61 questions: LangChain tutorial 74%, LlamaIndex defaults 49%, LangChain with the Ask My Docs retriever 97%, LlamaIndex with the Ask My Docs retriever 97%, Ask My Docs v2 97%. Context sent to the LLM: 2,366, 6,822, 2,760, 2,760 and 2,760 characters." width="820">
</p>

*(LC = LangChain, LI = LlamaIndex. The conversation rows use the Day 18 follow-up detector for every pipeline, so they compare retrievers, not memory.)*

Read it column by column:

- **The LangChain tutorial lands where Week 1 did.** 74% at #1 on the 61 questions; Ask My Docs v1 was at 80% on Day 14. Same idea, slightly bigger chunks.
- **LlamaIndex's defaults look worst at #1 and best on whole tables.** With whole documents as nodes, a table question gets the complete table (6/6), and the context is **2.5 times longer** (6,822 characters). But the wrong document often comes first: a whole-document vector is a blurry average of fifteen topics (Day 13's lesson, at its extreme). "Image's section first" is 0/16 because a whole-document node has no section at all, not because the images weren't found; 13 of 16 answers were in the context.
- **Plug the Ask My Docs retriever into either framework, and every number is identical to v2.** The framework costs no time you can measure here (the timing row moves by a few dozen milliseconds from run to run). It doesn't make retrieval better or worse; **the retriever does**.

So the question "is LangChain or LlamaIndex better for RAG?" has no answer as asked. Both are as good as the parts you put in them, and the defaults are a starting point, not a recommendation. You can only know that because you have a scorecard.

> 💡 Both frameworks *have* hybrid search, rerankers and parent retrieval (the table above). Configured like Ask My Docs, they'd score close to it. The point isn't that defaults are bad; it's that **you have to measure to know what you got.**

## Plugging in your own parts

[`frameworks.py`](code/ask_my_docs/frameworks.py), new in the package, connects Ask My Docs and the frameworks in both directions. Each adapter is a few lines, because each framework interface is small.

**Our embedding model, as a LangChain `Embeddings`:**

```python
class LangChainEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return _vectors(texts)

    def embed_query(self, text: str) -> list[float]:
        return _vectors([text])[0]
```

**The whole Ask My Docs retriever, as a LangChain retriever** (usable in any chain, agent or tool that takes one):

```python
class LangChainRetriever(BaseRetriever):
    index: Any
    k: int = config.TOP_K
    where: dict | None = CURRENT_ONLY

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> list[LCDocument]:
        hits = self.index.search(query, self.k, where=self.where)
        return [LCDocument(page_content=chunk.text, metadata=_metadata(chunk, score)) for chunk, score in hits]
```

`LlamaIndexEmbedding` and `LlamaIndexRetriever` do the same for LlamaIndex, and `AsIndex` goes the other way: a framework's retriever with the Ask My Docs interface, so the scorecard can measure it.

This is the most useful framework skill there is: **wrap your best component in the framework's interface** instead of replacing it with the framework's default.

## Ask My Docs v2.1 as a LangChain chain

[`4_ask_my_docs_chain.py`](code/4_ask_my_docs_chain.py) rebuilds the Ask My Docs answer pipeline as an LCEL chain. LangChain does the plumbing, and every part that was measured stays ours:

```python
retrieve = RunnableLambda(lambda q: {"question": q, "hits": to_hits(retriever.invoke(q))})  # v2 retriever (Days 10-13)
generate = RunnablePassthrough.assign(raw=itemgetter("messages") | llm | StrOutputParser())

chain = retrieve | RunnableLambda(augment) | generate | RunnableLambda(verify)
#       retriever   numbered sources +       ChatOpenAI     quotes, numbers and
#       adapter     prompt v3 (Days 15-16)                  citations checked (Days 15-16)
```

```
📚 Ask My Docs v2.1 as a LangChain chain · 8 documents · llama3.2
   chain: retrieve | augment | generate | verify

❓ How many vacation days do I get per year?
   sources:
  [1] 0.716 zentrova_handbook.md › Leave and Holidays
  [2] 0.642 zentrova_handbook.md › Remote Work
  [3] 0.615 zentrova_handbook.md › Parental Leave

💬 You get 27 days of paid annual leave per year, plus public holidays [1].

   ✅ 1 quote found in the sources
   ✅ citations check out
```

*(The sources are real output. The answer and the check results are an example; your model's will differ. Without an LLM, the script shows the sources only.)*

What the chain gets from LangChain, at no extra cost: `.batch()` to answer many questions in parallel, `.stream()` to show the answer as it's written, swapping `ChatOpenAI` for any other provider's chat model in one line, and callbacks and tracing, which is Day 27. What it doesn't change: the retriever, the prompt and the checks, so the scorecard still applies.

The package is now **v2.1**: v2.0 plus `frameworks.py`. The full app from Day 21 (`4_ask_my_docs.py`, v2.0) doesn't change; the chain above is its framework version.

## When to use a framework

**Reach for one when:**

- You need **integrations**: a loader for Confluence, a vector store you haven't used, a new LLM provider. That's where frameworks save the most time.
- You're **prototyping**, and want to try ten ideas in an afternoon.
- Your team **already uses one**, and shared conventions beat personal taste.
- You need the extras around the chain: streaming, batching, tracing, agents (Day 24).

**Write it yourself when:**

- The part is **the core of your quality**: retrieval, prompts and checks. You'll want to read, test and change every line.
- You need to **debug** it. Five lines are easy to write and hard to see into; Ask My Docs prints every score.
- **Upgrades break things.** Both frameworks reorganize their packages often. Code you own changes only when you change it.

The usual answer in practice is **both**: your measured components, wrapped in the framework's interfaces, glued together with the framework. That's Ask My Docs v2.1.

## Hands-on

From the repo root, after `pip install -r 22_Day_RAG_with_LangChain_and_LlamaIndex/requirements.txt`:

1. **LangChain:** `python 22_Day_RAG_with_LangChain_and_LlamaIndex/code/1_langchain_rag.py`. Try `"Can I bring my dog to work?"` as an argument.
2. **LlamaIndex:** `python 22_Day_RAG_with_LangChain_and_LlamaIndex/code/2_llamaindex_rag.py`. Read the prompts it prints.
3. **The scorecard:** `python 22_Day_RAG_with_LangChain_and_LlamaIndex/code/3_frameworks_vs_ask_my_docs.py`
4. **The chain:** `python 22_Day_RAG_with_LangChain_and_LlamaIndex/code/4_ask_my_docs_chain.py`

## 💻 Exercises: Day 22

### Level 1

1. Change the LangChain tutorial's `chunk_size` to 500, then to 4,000 (the default), and rerun script 3. Which eval set moves most?
2. Give LlamaIndex a `SentenceSplitter(chunk_size=128)`. What happens to hit@1, to whole-table questions and to the context size?
3. Rewrite LlamaIndex's chat prompt so it can refuse and must cite, and set it with `engine.update_prompts()`.

### Level 2

1. **Hybrid search, the framework way.** Build LangChain's `EnsembleRetriever` from a `BM25Retriever` and the vector retriever (you'll need `langchain-community` and `langchain-classic`), wrap it with `AsIndex`, and score it. How close does it get to v2's hybrid search?
2. **A reranker, the LlamaIndex way.** Add `SentenceTransformerRerank` (or your own postprocessor that calls our `rerank_scores`) to the LlamaIndex query engine, with `similarity_top_k=20`. Score it.
3. **Streaming.** Make `4_ask_my_docs_chain.py` print the answer as it streams. Which step has to change, and why can't `verify` run until the end?

### Level 3

1. **Ask My Docs in LlamaIndex.** Build a `RetrieverQueryEngine` with `LlamaIndexRetriever` and prompt v3, and check its answers with our `check()` and `check_citations()`. Compare it with the LangChain chain line by line.
2. **Upgrade-proofing.** Pin both frameworks, run the scorecard, then upgrade to the newest versions and run it again. Did anything change? This is the regression gate from Day 21, aimed at your dependencies.
3. **Find a default.** Pick any LangChain or LlamaIndex component you haven't used and find one default value in its source code that would matter for your documents.

Share your solutions in [`community-solutions/day-22/<your-username>/`](../community-solutions/README.md).

## Recap

- LangChain and LlamaIndex are **interfaces plus integrations**: every part of Ask My Docs has a counterpart in both.
- Their quick-starts make choices for you: **4,000-character or 1,024-token chunks**, **4 or 2 results**, vectors only, and prompts with **no refusal rule** (LlamaIndex's chat prompt even says never to reference the context).
- On the scorecard, the LangChain tutorial gets **74%** right at #1 and LlamaIndex's defaults **49%**, against **97%** for Ask My Docs v2. LlamaIndex's defaults also send **2.5× more context**.
- With the Ask My Docs retriever plugged in, **both frameworks score exactly like v2**: the framework is glue, and quality comes from the parts.
- `frameworks.py` wraps our embeddings and retriever in framework interfaces and back. **Ask My Docs v2.1** runs as a LangChain chain, with our retriever, prompt and checks.
- Use a framework for integrations, prototypes and plumbing; own the parts that decide your quality; **measure either way**.

🎉 **Great job!** You can now read any LangChain or LlamaIndex RAG code and know exactly what it does, and what it forgot. Tomorrow: **GraphRAG and knowledge graphs**, for questions about how things connect, that no single chunk can answer.

---

<div align="center">

[← Day 21](../21_Day_Review_Ask_My_Docs_v2/README.md) · [🏠 Home](../README.md) · [Day 23 →](../23_Day_GraphRAG_and_Knowledge_Graphs/README.md)

⭐ If this helped, star the repo so others can find it.

</div>
