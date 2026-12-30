<div align="center">

<img src="assets/banner.svg" alt="30 Days of RAG: learn RAG from basics to production" width="100%">

# 30 Days of RAG

**Learn Retrieval-Augmented Generation (RAG) from basics to production in 30 days.**
Hands-on, framework-agnostic, and runs on your laptop for free.

[![GitHub stars](https://img.shields.io/github/stars/arfin-parween/30-Days-Of-RAG?style=social)](https://github.com/arfin-parween/30-Days-Of-RAG/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/arfin-parween/30-Days-Of-RAG?style=social)](https://github.com/arfin-parween/30-Days-Of-RAG/network/members)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)

⭐ **Star this repo to keep track of your progress, and share it with someone learning AI.**

</div>

---

## Why this course?

Most RAG tutorials give you 30 unrelated notebooks and a LangChain import on line one. This one is different:

- **One project, 30 days.** You build a single app, **Ask My Docs**, on Day 1 and improve it every day. By Day 30 it is deployed and you can show it off.
- **Build it by hand first.** Week 1 uses plain Python and an LLM. Frameworks show up in Week 4, once you know what they do under the hood.
- **Measure everything.** From Day 6 on, every change is checked against a small evaluation set. You will know whether a trick helped instead of guessing.
- **Free to run.** Every lesson works with [Ollama](https://ollama.com) on your own machine, or with any free OpenAI-compatible API.
- **Basics to advanced.** Embeddings, chunking, vector databases, hybrid search, rerankers, evaluation, GraphRAG, agentic RAG, security and deployment.

## What you'll build

**Ask My Docs**: a question-answering app over your own documents. Every box below is a lesson, and the app grows a little every day.

<p align="center">
  <img src="assets/rag_architecture.svg" alt="Ask My Docs architecture: documents are loaded, chunked, embedded and stored; questions are embedded, matched, put into a prompt and answered by an LLM with citations" width="100%">
</p>

<p align="center">
  <img src="03_Day_Embeddings_and_Similarity_Search/images/semantic_search.gif" alt="Animation of semantic search finding the nearest sentences to a question" width="640">
  <br><sub>Semantic search from <a href="03_Day_Embeddings_and_Similarity_Search/README.md">Day 3</a>, drawn from real embeddings</sub>
</p>

## Who is this for?

- Developers who know basic Python and want to build real LLM apps
- Students preparing for AI engineering roles
- Anyone who has used ChatGPT and wondered how "chat with your PDF" actually works

You do not need a machine learning background.

## How to use this repo

1. **Star** ⭐ and **fork** the repo.
2. Follow the [setup steps in Day 1](01_Day_Introduction_to_RAG/README.md#setup).
3. Do one day at a time. Each day takes about 1 to 2 hours.
4. Do the exercises, then share your solution in [`community-solutions/`](community-solutions/README.md).
5. Stuck? Ask in [Discussions](https://github.com/arfin-parween/30-Days-Of-RAG/discussions).

## Course outline

| Day | Topic | Status |
|:---:|-------|:------:|
| | **Week 1: Foundations (no frameworks)** | |
| 01 | [Introduction to RAG](01_Day_Introduction_to_RAG/README.md) | ✅ |
| 02 | [Tokens, Context Windows and Prompting](02_Day_Tokens_Context_Windows_and_Prompting/README.md) | ✅ |
| 03 | [Embeddings and Similarity Search](03_Day_Embeddings_and_Similarity_Search/README.md) | ✅ |
| 04 | [Your First RAG Pipeline](04_Day_Your_First_RAG_Pipeline/README.md) | ✅ |
| 05 | [Loading Documents (PDF, HTML, Markdown)](05_Day_Loading_Documents/README.md) | ✅ |
| 06 | [Chunking Strategies and Your First Eval Set](06_Day_Chunking_and_Evaluation/README.md) | ✅ |
| 07 | [Review: Ask My Docs v1](07_Day_Review_Ask_My_Docs_v1/README.md) | ✅ |
| | **Week 2: Better Retrieval** | |
| 08 | [Vector Databases](08_Day_Vector_Databases/README.md) | ✅ |
| 09 | [Metadata and Filtering](09_Day_Metadata_and_Filtering/README.md) | ✅ |
| 10 | [Hybrid Search (BM25 + Vectors)](10_Day_Hybrid_Search/README.md) | ✅ |
| 11 | [Rerankers](11_Day_Rerankers/README.md) | ✅ |
| 12 | [Query Rewriting, Multi-Query and HyDE](12_Day_Query_Rewriting/README.md) | ✅ |
| 13 | [Parent-Document and Contextual Retrieval](13_Day_Parent_and_Contextual_Retrieval/README.md) | ✅ |
| 14 | [Review: Comparing Retrieval Strategies](14_Day_Review_Retrieval_Strategies/README.md) | ✅ |
| | **Week 3: Generation and Evaluation** | |
| 15 | [Grounded Prompts and Saying "I Don't Know"](15_Day_Grounded_Prompts_and_I_Dont_Know/README.md) | ✅ |
| 16 | [Citations and Source Attribution](16_Day_Citations_and_Source_Attribution/README.md) | ✅ |
| 17 | [Evaluating RAG (Metrics and LLM-as-Judge)](17_Day_Evaluating_RAG/README.md) | ✅ |
| 18 | [Conversational RAG](18_Day_Conversational_RAG/README.md) | ✅ |
| 19 | [Structured Outputs and Tables](19_Day_Structured_Outputs_and_Tables/README.md) | ✅ |
| 20 | [Multimodal RAG](20_Day_Multimodal_RAG/README.md) | ✅ |
| 21 | [Review: Ask My Docs v2 with a Scorecard](21_Day_Review_Ask_My_Docs_v2/README.md) | ✅ |
| | **Week 4: Advanced and Production** | |
| 22 | [RAG with LangChain and LlamaIndex](22_Day_RAG_with_LangChain_and_LlamaIndex/README.md) | ✅ |
| 23 | [GraphRAG and Knowledge Graphs](23_Day_GraphRAG_and_Knowledge_Graphs/README.md) | ✅ |
| 24 | [Agentic RAG](24_Day_Agentic_RAG/README.md) | ✅ |
| 25 | [RAG over MCP](25_Day_RAG_over_MCP/README.md) | ✅ |
| 26 | [Caching, Latency and Cost](26_Day_Caching_Latency_and_Cost/README.md) | ✅ |
| 27 | [Observability and Tracing](27_Day_Observability_and_Tracing/README.md) | ✅ |
| 28 | [RAG Security: Prompt Injection and Access Control](28_Day_RAG_Security/README.md) | ✅ |
| 29 | [Deploying Your RAG App](29_Day_Deploying_Your_RAG_App/README.md) | ✅ |
| 30 | [Capstone and What to Learn Next](30_Day_Capstone_and_What_to_Learn_Next/README.md) | ✅ |

✅ All 30 days are published. Finished? Build [your capstone](30_Day_Capstone_and_What_to_Learn_Next/README.md#your-capstone) and share it in [Discussions](https://github.com/arfin-parween/30-Days-Of-RAG/discussions).

## Repository structure

```
30-Days-Of-RAG/
├── 01_Day_Introduction_to_RAG/   # one folder per day: README + code
├── 02_Day_Tokens_Context_Windows_and_Prompting/
├── 03_Day_Embeddings_and_Similarity_Search/
├── 04_Day_Your_First_RAG_Pipeline/
├── 05_Day_Loading_Documents/
├── 06_Day_Chunking_and_Evaluation/
├── 07_Day_Review_Ask_My_Docs_v1/ # Week 1 as one package, plus the full scorecard
├── 08_Day_Vector_Databases/
├── ...
├── 14_Day_Review_Retrieval_Strategies/ # Week 2 scorecard: every retrieval technique, measured
├── 15_Day_Grounded_Prompts_and_I_Dont_Know/
├── 16_Day_Citations_and_Source_Attribution/
├── 17_Day_Evaluating_RAG/
├── 18_Day_Conversational_RAG/
├── 19_Day_Structured_Outputs_and_Tables/
├── 20_Day_Multimodal_RAG/
├── 21_Day_Review_Ask_My_Docs_v2/ # Week 3 scorecard and regression gate: every eval set in one run
├── 22_Day_RAG_with_LangChain_and_LlamaIndex/ # its own requirements.txt: the two frameworks
├── 23_Day_GraphRAG_and_Knowledge_Graphs/
├── 24_Day_Agentic_RAG/
├── 25_Day_RAG_over_MCP/         # its own requirements.txt: the MCP Python SDK
├── 26_Day_Caching_Latency_and_Cost/
├── 27_Day_Observability_and_Tracing/
├── 28_Day_RAG_Security/
├── 29_Day_Deploying_Your_RAG_App/  # its own requirements.txt: FastAPI, uvicorn, pytest
├── 30_Day_Capstone_and_What_to_Learn_Next/ # Ask My Docs v3.0 on your own documents, and a worked example
├── assets/                       # banner, diagrams, scripts that generate the visuals
├── data/                         # sample documents (Markdown, PDF, HTML) used across the course
│   ├── archive/                  # an outdated policy, for the filtering lesson (Day 9)
│   ├── metadata/                 # catalog.json: department, status and date per document; access.json: who may read what (Day 28)
│   ├── tables/                   # documents with tables: HTML, Markdown and PDF (Day 19)
│   ├── images/                   # a visual guide with diagrams, charts, a screenshot and a scan (Day 20)
│   ├── graph/                    # a handwritten knowledge graph of the documents: entities and triples (Day 23)
│   ├── security/                 # a vendor FAQ with a prompt injection, and two restricted documents (Day 28)
│   └── eval/                     # eval sets: everyday, exact-term, messy, unanswerable questions; claims; judged answers; conversations; table questions; structured replies; image questions; image descriptions; the scorecard baseline; multi-hop and global questions; agent plans; security attacks
├── community-solutions/          # your exercise solutions, by day
├── translations/                 # the course in other languages
├── requirements.txt
└── .env.example                  # copy to .env and pick your LLM provider
```

## Contributing

Contributions are welcome and appreciated. You can:

- 🌍 **Translate** a day into your language
- 💡 **Share** your exercise solutions
- 🐛 **Fix** typos, broken links or code
- 📝 **Suggest** a topic or a better explanation

Read [CONTRIBUTING.md](CONTRIBUTING.md) to get started. Look for issues labelled [`good first issue`](https://github.com/arfin-parween/30-Days-Of-RAG/labels/good%20first%20issue).

## Contributors

Thanks to everyone who has helped make this course better.

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/shumaimai"><img src="https://avatars.githubusercontent.com/u/172192585?v=4&size=80" width="80px" height="80px" alt="shumaimai"/><br /><sub><b>shumaimai</b></sub></a><br /><a href="https://github.com/arfin-parween/30-Days-Of-RAG/commits?author=shumaimai" title="Code">💻</a> <a href="https://github.com/arfin-parween/30-Days-Of-RAG/commits?author=shumaimai" title="Tests">⚠️</a> <a href="https://github.com/arfin-parween/30-Days-Of-RAG/commits?author=shumaimai" title="Documentation">📖</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://ndudroid.github.io/portfolio/"><img src="https://avatars.githubusercontent.com/u/335715857?v=4&size=80" width="80px" height="80px" alt="Bindu Maligi"/><br /><sub><b>Bindu Maligi</b></sub></a><br /><a href="https://github.com/arfin-parween/30-Days-Of-RAG/commits?author=nduDroid" title="Code">💻</a></td>
    </tr>
  </tbody>
</table>

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

## Star history

[![Star History Chart](https://api.star-history.com/svg?repos=arfin-parween/30-Days-Of-RAG&type=Date)](https://star-history.com/#arfin-parween/30-Days-Of-RAG&Date)

## License

Code and content are released under the [MIT License](LICENSE).

---

<div align="center">

If this course helped you, give it a ⭐. It helps other learners find it.

[Start Day 1 →](01_Day_Introduction_to_RAG/README.md)

</div>
