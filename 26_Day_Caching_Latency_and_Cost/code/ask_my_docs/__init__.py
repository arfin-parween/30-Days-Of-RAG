"""Ask My Docs v2: question answering over your own documents, with a scorecard.

Every module is one step of the pipeline, and the day that introduced it:

    config.py      all settings in one place                       (Day 7)
    llm.py         talk to any OpenAI-compatible LLM               (Days 1-2)
    prompt.py      the prompts (v0-v3) and the context block       (Days 2, 5, 15, 16)
    embeddings.py  text -> vectors                                 (Day 3)
    index.py       embed chunks, cache them, search them           (Days 3-4)
    vectorstore.py the same, in a vector database (Chroma)         (Day 8)
    metadata.py    document metadata and search filters            (Day 9)
    bm25.py        keyword search, written by hand                 (Day 10)
    hybrid.py      vectors + keywords, fused with RRF              (Day 10)
    rerank.py      re-order candidates with a cross-encoder        (Day 11)
    query.py       rewrite, multi-query and HyDE before searching  (Day 12)
    parents.py     search small chunks, return their parent section (Day 13)
    contextual.py  give every chunk the context it lost           (Day 13)
    loaders.py     files and web pages -> Documents                (Day 5)
    cleaning.py    fix extracted text                              (Day 5)
    chunkers.py    Documents -> chunks                             (Day 6)
    grounding.py   relevance gate and answer checks                (Day 15)
    citations.py   check citations, attribute sentences to sources (Day 16)
    metrics.py     answer metrics without an LLM, agreement stats  (Day 17)
    judge.py       LLM-as-judge: correctness and faithfulness      (Day 17)
    conversation.py follow-ups -> standalone questions, history    (Day 18)
    tables.py      tables -> Markdown tables -> one chunk per row  (Day 19)
    structured.py  JSON outputs: find, parse, validate, ground     (Day 19)
    images.py      describe images, CLIP search, images to the LLM (Day 20)
    pipeline.py    retrieve -> augment -> generate                 (Day 4)
    evaluate.py    score retrieval and answers                     (Days 6-7, 15, 17)
    scorecard.py   every eval set in one run, compared to a baseline (Day 21)
    frameworks.py  Ask My Docs inside LangChain and LlamaIndex, and back (Day 22)
    graph.py       a knowledge graph: entities, facts, multi-hop and global search (Day 23)
    agent.py       an agent loop: the LLM picks tools until it can answer   (Day 24)
    mcp_server.py  Ask My Docs as an MCP server: tools, resources, a prompt (Day 25)
    cache.py       exact and semantic caches, stage timings, token costs (Day 26)
"""

__version__ = "2.5"
