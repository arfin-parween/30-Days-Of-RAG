# Ask My Docs: ask-the-course

Retrieval measured with Ask My Docs v3.0 (30 Days of RAG): hybrid search, a reranker and parent sections.

| | |
|---|---|
| documents | 29 |
| chunks | 232 |
| injection findings quarantined | 0 |
| injection findings kept (trusted sources) | 59 |
| eval questions | 23 |
| hit@1 | 14/23 (61%) |
| hit@3 | 17/23 (74%) |
| MRR | 0.67 |
| median search time | 223 ms (your machine) |

## Questions where the right section wasn't first

- "Why does loading documents carefully matter?"  ->  #1 05_Day_Loading_Documents/README.md › One shape for every file: the Document  (answer in: 05_Day_Loading_Documents/README.md, not in the top 3)
- "Why can't I embed a whole long document as one chunk?"  ->  #1 03_Day_Embeddings_and_Similarity_Search/README.md › When embeddings get it wrong  (answer in: 06_Day_Chunking_and_Evaluation/README.md, not in the top 3)
- "users type vague questions, what can I do before searching?"  ->  #1 12_Day_Query_Rewriting/README.md › Real users don't type eval questions  (answer in: 12_Day_Query_Rewriting/README.md, #2)
- "How do I search small precise chunks but still give the LLM the whole section?"  ->  #1 09_Day_Metadata_and_Filtering/README.md › Filter before the search, not after  (answer in: 13_Day_Parent_and_Contextual_Retrieval/README.md, not in the top 3)
- "Can I skip the LLM call when nothing relevant is found?"  ->  #1 07_Day_Review_Ask_My_Docs_v1/README.md › Can a score threshold catch unanswerable questions?  (answer in: 15_Day_Grounded_Prompts_and_I_Dont_Know/README.md, not in the top 3)
- "How do I make single table rows searchable?"  ->  #1 19_Day_Structured_Outputs_and_Tables/README.md › Rows find it, the whole table answers it  (answer in: 19_Day_Structured_Outputs_and_Tables/README.md, not in the top 3)
- "How can a RAG app answer questions about images?"  ->  #1 20_Day_Multimodal_RAG/README.md › Seven images  (answer in: 20_Day_Multimodal_RAG/README.md, #2)
- "Should I use LangChain or write my own pipeline?"  ->  #1 22_Day_RAG_with_LangChain_and_LlamaIndex/README.md › LangChain, the tutorial way  (answer in: 22_Day_RAG_with_LangChain_and_LlamaIndex/README.md, not in the top 3)
- "What does Microsoft GraphRAG do that the small graph doesn't?"  ->  #1 23_Day_GraphRAG_and_Knowledge_Graphs/README.md › Building the graph  (answer in: 23_Day_GraphRAG_and_Knowledge_Graphs/README.md, #2)
