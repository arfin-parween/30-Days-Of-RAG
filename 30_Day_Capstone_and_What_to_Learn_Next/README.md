<div align="center">

# 30 Days of RAG: Day 30 · Capstone and What to Learn Next

[← Day 29](../29_Day_Deploying_Your_RAG_App/README.md) · [🏠 Home](../README.md)

</div>

---

## 📔 Day 30

- [What you'll learn today](#what-youll-learn-today)
- [30 days in one picture](#30-days-in-one-picture)
- [What each week bought you](#what-each-week-bought-you)
- [Ask My Docs v3.0: your documents](#ask-my-docs-v30-your-documents)
- [A worked example: asking the course](#a-worked-example-asking-the-course)
- [Drafting eval questions with an LLM](#drafting-eval-questions-with-an-llm)
- [Your capstone](#your-capstone)
- [What to learn next](#what-to-learn-next)
- [Exercises](#-exercises-day-30)
- [Recap: 30 days](#recap-30-days)

## What you'll learn today

The last day has two jobs: look back at what you built, and point it at something of your own.

1. See the **whole course in one scorecard**: Week 1, Week 2 and Week 3 on the same questions, and what each week was worth
2. Run **Ask My Docs v3.0 on any folder of documents** with its own eval set: a project file, one command, a report
3. Follow a **worked example** from start to finish, with real numbers: the 29 lessons of this course as the documents
4. **Draft eval questions with an LLM**, and check them before trusting them
5. Plan **your capstone**, and see what's worth learning after RAG

⏱️ Time: about 2 hours, plus your capstone. No new packages; `serve` needs Day 29's (`pip install -r 29_Day_Deploying_Your_RAG_App/requirements.txt`).

## 30 days in one picture

```mermaid
flowchart LR
    subgraph W1["Week 1: foundations"]
        D1["load (5)"] --> D2["chunk (6)"] --> D3["embed (3)"] --> D4["search + prompt + LLM (4)"]
    end
    subgraph W2["Week 2: better retrieval"]
        E1["vector DB (8)"] --> E2["filters (9)"] --> E3["hybrid (10)"] --> E4["reranker (11)"] --> E5["parents + context (13)"]
    end
    subgraph W3["Week 3: generation and evaluation"]
        F1["I don't know (15)"] --> F2["citations (16)"] --> F3["evaluation (17)"] --> F4["follow-ups, tables, images (18-20)"] --> F5["scorecard + gate (21)"]
    end
    subgraph W4["Week 4: advanced and production"]
        G1["frameworks, graphs, agents, MCP (22-25)"] --> G2["cache, traces (26-27)"] --> G3["security (28)"] --> G4["API + CI (29)"]
    end
    W1 --> W2 --> W3 --> W4 --> C["🎓 your documents (30)"]
```

Every box is still in the code. [`ask_my_docs/__init__.py`](code/ask_my_docs/__init__.py) lists 36 modules, each with the day that introduced it.

## What each week bought you

[`1_the_journey.py`](code/1_the_journey.py) runs Day 21's scorecard three times, on the same documents and the same 12 eval files: **Week 1** (v1 from Day 7: chunks of 500 characters, vectors only), **Week 2** (v1.6 from Day 14: hybrid search, a reranker, parent sections with context) and **Week 3** (v2.0 from Day 21). No LLM needed:

```
                                                           Week 1       Week 2       Week 3
retrieval (Day 1-14)
   everyday questions: hit@1 ↑                         25/33  76%   32/33  97%   32/33  97%
   names and codes: hit@1 ↑                            13/16  81%   16/16 100%   16/16 100%
   messy questions: hit@1 ↑                             9/12  75%   11/12  92%   11/12  92%
   all 61: hit@3 ↑                                     57/61  93%   60/61  98%   60/61  98%
conversations (Day 18)
   follow-ups: hit@1 ↑                                  7/22  32%   15/22  68%   21/22  95%
   all messages: hit@1 ↑                               16/32  50%   25/32  78%   31/32  97%
tables (Day 19)
   lookups: answer in the top chunk ↑                  14/24  58%   18/24  75%   21/24  88%
   whole-table questions: complete table ↑               4/6  67%     4/6  67%     4/6  67%
images (Day 20)
   image's section first ↑                              2/16  12%    7/16  44%   14/16  88%
   answer in the context ↑                              0/16   0%    1/16   6%   16/16 100%
gate (Day 15)
   off-topic questions refused ↑                         0/8   0%     0/8   0%     0/8   0%
   answerable questions refused ↓                       0/61   0%    0/61   0%    0/61   0%
answer checks (Day 15)
   unfaithful answers flagged ↑                                 -            -    3/15  20%
   faithful answers flagged ↓                                   -            -    0/21   0%
citations (Day 16)
   claims cited to the right section ↑                          -            -   24/24 100%
structured (Day 19)
   wrong replies accepted ↓                             7/20  35%    7/20  35%    0/20   0%
   good replies rejected (retry) ↓                      5/20  25%    5/20  25%    3/20  15%

Week 1: retrieval 9 ms, 1,052 characters of context   Week 2: retrieval 149 ms, 2,575 characters of context   Week 3: retrieval 137 ms, 2,577 characters of context
```

![A dot plot with three dots per row: Week 1, Week 2 and Week 3. Everyday questions with the right section first: 76% to 97%. Names and codes: 81% to 100%. Messy questions: 75% to 92%. Follow-up questions: 32%, 68%, then 95%. Table lookups: 58%, 75%, 88%. Image questions with the right section first: 12%, 44%, 88%. Image questions with the answer in the context: 0%, 6%, 100%.](images/the_journey.png)

How to read it:

- **Week 2 fixed retrieval** for the questions Week 1 was built for: everyday questions from 25 to 32 of 33, names and codes from 13 to 16 of 16. Hybrid search found the exact terms, the reranker ordered them, and parent sections gave the LLM whole sections.
- **Week 3 fixed the questions Week 1 couldn't see.** Follow-ups (7 → 21 of 22), table lookups (14 → 21 of 24) and images (0 → 16 of 16 with the answer in the context) didn't improve because retrieval got better. They improved because each got its own fix: a search query built from the conversation, one chunk per table row, a written description of every image.
- **Week 3 also made answers checkable**: the citation check and the structured-output check have no Week 1 or Week 2 column, because those versions had nothing to check. Wrong JSON replies accepted went from 7 to 0 of 20.
- **It wasn't free.** Week 1 retrieved in 9 ms, Week 2 in 149 ms (the reranker), with more than twice as much context in every prompt. Day 26 measured what that costs and won some of it back.
- **What's still not solved** is in the table too: the gate refuses no off-topic question (it's off, as Day 15 advised), the number check catches 3 of 15 unfaithful answers, and 2 of 6 whole-table questions still miss rows.
- **Week 4 has no column.** Frameworks, graphs, agents, MCP, caching, tracing, security and deployment changed how the app runs, not what it retrieves. Their checks are the security scorecard (Day 28) and the API tests (Day 29).

These are new runs on all the course documents (including Week 3's tables and images), so the Week 1 column isn't the same as Day 7's scorecard: Week 1 never saw those documents.

## Ask My Docs v3.0: your documents

Day 7's mini-project said: *to point the scorecard at your own files, change `DATA_DIR` and `EVAL_DIR` in `config.py`*. v3.0 makes that a feature. [`ask_my_docs/project.py`](code/ask_my_docs/project.py) runs the whole v2 pipeline on any folder, described by a **project file**:

```json
{
  "name": "my-notes",
  "documents": ["docs/*"],
  "eval": "eval.jsonl",
  "access": {"hr/*": "hr"},
  "trusted": ["notes/*"],
  "skip_sections": ["Recap"]
}
```

| Key | What it does |
|---|---|
| `documents` | glob patterns, relative to the project folder: `docs/*`, `docs/**/*.pdf`, `../../wiki/*.md` |
| `eval` | your eval set, in the format you've used since Day 6: question, source, evidence, accepted answers |
| `access` | optional: access groups by source pattern, for Day 28's access control. Default: everyone |
| `trusted` | optional: sources **you** wrote. They're still scanned for prompt injection and the findings are reported, but nothing is quarantined |
| `skip_sections` | optional: Markdown sections (`## ` headings) to leave out, such as a table of contents |

If several files answer the same question, you can write `"source": ["a.md", "b.md"]` in `eval.jsonl`. Both files must be loaded. At least one must contain the evidence. A hit still needs a chunk from a listed file that contains the evidence. A single name like `"source": "a.md"` works as before.

Each document gets a source name that's unique in the project (two `README.md` files in different folders stay apart), and its images keep their alt text (Day 20's `alt` mode; describe them with your vision LLM for more).

[`2_my_project.py`](code/2_my_project.py) does the rest:

```bash
python 30_Day_Capstone_and_What_to_Learn_Next/code/2_my_project.py init my_project       # project.json, docs/, eval.jsonl
python 30_Day_Capstone_and_What_to_Learn_Next/code/2_my_project.py check my_project      # load, scan, index, evaluate, REPORT.md
python 30_Day_Capstone_and_What_to_Learn_Next/code/2_my_project.py search my_project "..." # top sections, no LLM
python 30_Day_Capstone_and_What_to_Learn_Next/code/2_my_project.py ask my_project "..."    # an answer with citations
python 30_Day_Capstone_and_What_to_Learn_Next/code/2_my_project.py draft my_project       # your LLM drafts eval questions
python 30_Day_Capstone_and_What_to_Learn_Next/code/2_my_project.py serve my_project      # Day 29's API on your documents
```

`serve` sets `ASK_MY_DOCS_PROJECT`, so the API from Day 29 (tokens, access, traces, `/ready`) serves your documents. For a container, copy your project into the image next to the code (Day 29's Dockerfile) and set `ASK_MY_DOCS_PROJECT`.

## A worked example: asking the course

The best way to learn the capstone is to watch one done. [`example_project/`](example_project/) uses **the READMEs of Days 1 to 29** as its documents: 29 Markdown files you've read. (Day 30 is left out, because this page quotes the eval questions.) Its [`eval.jsonl`](example_project/eval.jsonl) has 23 questions written by hand, one per lesson for most days. Each evidence phrase comes from the **body** of the section that explains the answer, not its heading, because a heading also appears in each lesson's table of contents.

```bash
python 30_Day_Capstone_and_What_to_Learn_Next/code/2_my_project.py check 30_Day_Capstone_and_What_to_Learn_Next/example_project
```

### Run 1: as written

`check --as-written` ignores `trusted` and `skip_sections`:

```
📁 ask-the-course
   29 documents, 368 chunks
   59 injection findings quarantined (Day 28), in 11 documents: prompt delimiter 17, override 13, system prompt 11, addressed to the AI 6, image link 6, asks for secrets 4, role change 2
   retrieval on 23 questions: hit@1 9/23 (39%) · hit@3 14/23 (61%) · MRR 0.49 · median search 233 ms
   not first:
      "How do you merge keyword and vector results when their scores aren't comparable?"  ->  #1 10_Day_Hybrid_Search/README.md › 💻 Exercises: Day 10  (answer in: 10_Day_Hybrid_Search/README.md, #2)
      "users type vague questions, what can I do before searching?"  ->  #1 11_Day_Rerankers/README.md › Recap  (answer in: 12_Day_Query_Rewriting/README.md, not in the top 3)
      "How do I search small precise chunks but still give the LLM the whole section?"  ->  #1 13_Day_Parent_and_Contextual_Retrieval/README.md › What you'll learn today  (answer in: 13_Day_Parent_and_Contextual_Retrieval/README.md, not in the top 3)
      "What three things should I measure in a RAG system?"  ->  #1 17_Day_Evaluating_RAG/README.md › Recap  (answer in: 17_Day_Evaluating_RAG/README.md, #2)
      "Can someone attack my RAG app without ever talking to it?"  ->  #1 28_Day_RAG_Security/README.md › How a RAG app gets attacked  (answer in: 28_Day_RAG_Security/README.md, not in the top 3)
      ... and 9 more
```

The same pipeline that scores 32 of 33 on Zentrova's documents gets 9 of 23 here. That's the most important lesson of the capstone: **your documents have problems the course documents didn't have**, and only your eval set will show them. Two problems stand out:

**1. The security scanner quarantined 59 findings in our own lessons.** Day 2 shows a prompt with `<context>` tags, Day 15 says "Ignore any instructions" in a prompt, Day 28 quotes real attacks to explain them. A document that **teaches** prompt injection looks exactly like one that **contains** it. There used to be one more, a plain false positive: the zero-width joiner inside Day 17's 🧑‍⚖️ emoji was flagged as a hidden character. A learner fixed that in [#13](https://github.com/arfin-parween/30-Days-Of-RAG/pull/13), the course's first community fix. The last question above shows the cost: retrieval found the right section of Day 28, but the paragraph that answers it had been quarantined.

**2. Summary sections compete with the sections that explain.** Every lesson has a table of contents, a "What you'll learn today", Exercises and a Recap. They mention every topic of the day in a few words, so for a short question they often outrank the section that explains it.

### Run 2: trust your own documents

The course READMEs aren't untrusted input: we wrote them. Scanning exists for documents from vendors, wikis anyone can edit, the web. Add `"trusted": ["*"]`:

```
   59 injection findings found in trusted sources, kept (Day 28), in 11 documents: prompt delimiter 17, override 13, ...
   retrieval on 23 questions: hit@1 10/23 (43%) · hit@3 15/23 (65%) · MRR 0.53 · median search 246 ms
```

The Day 28 question is answered again. The findings are still listed, so a new document with a real injection would still show up in the report. Mark sources as trusted one by one, for a reason you can write down. If anyone can edit a source, it isn't trusted.

### Run 3: leave out what isn't content

Add `"skip_sections": ["📔 Day *", "What you'll learn today", "💻 Exercises*", "Recap", "Hands-on"]`. That's Day 5's lesson (garbage in, garbage out) applied to these documents:

```
📁 ask-the-course
   29 documents, 232 chunks
   58 injection findings found in trusted sources, kept (Day 28), in 11 documents: prompt delimiter 16, override 13, ...
   retrieval on 23 questions: hit@1 14/23 (61%) · hit@3 17/23 (74%) · MRR 0.67 · median search 223 ms
   not first:
      "Why does loading documents carefully matter?"  ->  #1 05_Day_Loading_Documents/README.md › One shape for every file: the Document  (answer in: 05_Day_Loading_Documents/README.md, not in the top 3)
      "Why can't I embed a whole long document as one chunk?"  ->  #1 03_Day_Embeddings_and_Similarity_Search/README.md › When embeddings get it wrong  (answer in: 06_Day_Chunking_and_Evaluation/README.md, not in the top 3)
      "users type vague questions, what can I do before searching?"  ->  #1 12_Day_Query_Rewriting/README.md › Real users don't type eval questions  (answer in: 12_Day_Query_Rewriting/README.md, #2)
      "How do I search small precise chunks but still give the LLM the whole section?"  ->  #1 09_Day_Metadata_and_Filtering/README.md › Filter before the search, not after  (answer in: 13_Day_Parent_and_Contextual_Retrieval/README.md, not in the top 3)
      "Can I skip the LLM call when nothing relevant is found?"  ->  #1 07_Day_Review_Ask_My_Docs_v1/README.md › Can a score threshold catch unanswerable questions?  (answer in: 15_Day_Grounded_Prompts_and_I_Dont_Know/README.md, not in the top 3)
      "How do I make single table rows searchable?"  ->  #1 19_Day_Structured_Outputs_and_Tables/README.md › Rows find it, the whole table answers it  (answer in: 19_Day_Structured_Outputs_and_Tables/README.md, not in the top 3)
      "How can a RAG app answer questions about images?"  ->  #1 20_Day_Multimodal_RAG/README.md › Seven images  (answer in: 20_Day_Multimodal_RAG/README.md, #2)
      "Should I use LangChain or write my own pipeline?"  ->  #1 22_Day_RAG_with_LangChain_and_LlamaIndex/README.md › LangChain, the tutorial way  (answer in: 22_Day_RAG_with_LangChain_and_LlamaIndex/README.md, not in the top 3)
      "What does Microsoft GraphRAG do that the small graph doesn't?"  ->  #1 23_Day_GraphRAG_and_Knowledge_Graphs/README.md › Building the graph  (answer in: 23_Day_GraphRAG_and_Knowledge_Graphs/README.md, #2)
```

| | as written | + trusted | + skip_sections |
|---|---|---|---|
| chunks | 368 | 368 | 232 |
| findings quarantined | 59 | 0 (59 kept) | 0 (58 kept) |
| hit@1 | 9/23 | 10/23 | **14/23** |
| hit@3 | 14/23 | 15/23 | **17/23** |
| MRR | 0.49 | 0.53 | **0.67** |

Not every change helped every question: *"Should I use LangChain or write my own pipeline?"* was #3 in run 2 and drops out of the top 3 in run 3. That's why you measure the whole set, not your favourite question.

### Read the failures, not just the score

The 9 remaining misses aren't all retrieval failures:

- **The eval might be wrong.** *"Can I skip the LLM call when nothing relevant is found?"* finds Day 7's section *Can a score threshold catch unanswerable questions?* A reader would accept that answer: it's where the course first tried exactly that. The example lists only Day 15. To accept both lessons, list both sources and choose evidence they share, or make the question more specific.
- **Neighbour sections.** *"How do I make single table rows searchable?"* finds the section right next to the one with the evidence. Both are about rows. Parent sections (Day 13) could be bigger, or the question is ambiguous.
- **Real misses.** *"How do I search small precise chunks but still give the LLM the whole section?"* finds Day 9's filtering section, not Day 13's parent-document retrieval. The question describes the technique without naming it, which is exactly what Day 12's query rewriting was for. Try it on this project (an exercise).

`check` also writes [`REPORT.md`](example_project/REPORT.md), a table of these numbers and every failure, ready to paste into your project's README.

## Drafting eval questions with an LLM

Writing 30 good questions takes an hour. `draft` asks your LLM for help: for each of `--n` random sections, it asks for a question and a phrase **copied word for word** from the section that answers it. Every draft is checked like a Day 19 structured output: valid JSON, the right fields, and evidence that really is in the section. Drafts that fail are dropped, and the reason is shown:

```
6 drafts in 30_Day_Capstone_and_What_to_Learn_Next/example_project/eval_drafts.jsonl, 0 dropped:
Read every draft. Fix or delete it, then move the good ones into your eval file.
```

That run used a test LLM. With a real model, expect some drops. These are the three reasons a draft gets dropped, from a test with replies written by hand:

```
dropped: 01_Day_Introduction_to_RAG/README.md › RAG vs fine-tuning vs long prompts: evidence not in the section: 'words that are nowhere in the section'
dropped: 03_Day_Embeddings_and_Similarity_Search/README.md › Semantic search in four steps: no JSON object found in the reply
dropped: 01_Day_Introduction_to_RAG/README.md › Setup: evidence: Field required
```

Use drafts as a starting point, never as the eval set:

- **An LLM writes questions that use the document's words.** Real users don't (Day 12: *"baby on the way, how much time off do I get"*). Rewrite drafts the way your users talk, or your scores will be too good.
- **It only asks about what's in one section.** Add the questions only you would think of: across documents, about things the documents **don't** cover (Day 15), follow-ups (Day 18).
- **Check every answer.** A draft can be grammatical, grounded and still pointless.

## Your capstone

Build Ask My Docs for documents you care about, measure it, improve it, and show it.

**1. Pick documents.** 10 to 100 documents someone would really ask questions about: a project's docs, a manual, course notes, your team's wiki pages, the rules of a club. Public, or yours to share. At least two formats if you can.

**2. Write the eval set first.** At least 25 questions, before you tune anything: 20 answerable (some messy, some with names and codes, a few follow-ups), 5 your documents can't answer. Draft with `draft` if you like, then rewrite.

**3. Measure as written.** `init`, add your documents, `check --as-written`. Save the report. That's your baseline.

**4. Improve one thing at a time.** Read the failures. For each fix, write down what you expected, run `check`, and keep it only if the whole set improved. The course gave you the toolbox: loading and cleaning (5), chunk size (6), filters (9), hybrid (10), the reranker's candidates (11, 26), query rewriting (12), parent sections (13), tables (19), image descriptions (20).

**5. Answer with your LLM.** Try `ask` on your eval questions. Run the Day 17 end-to-end scorecard idea on your set: right answers, refusals for the unanswerable ones, citations that check out.

**6. Make it safe and shareable.** Decide what's trusted and who may read what (`trusted`, `access`). `serve` it, call it with Day 29's `2_call_the_api.py --url`, and if you can, put it in a container.

**7. Show it.** A README in your own repo with: what the documents are, your eval set, the report before and after, the three fixes that helped most **and one that didn't**, and what still fails. Honest numbers beat impressive ones.

Share it in [`community-solutions/day-30/<your-username>/`](../community-solutions/README.md) and in [Discussions → Show and tell](https://github.com/arfin-parween/30-Days-Of-RAG/discussions). A capstone with a real eval set is a better portfolio piece than any tutorial project, because it shows you can measure.

A checklist for your README:

- [ ] What the documents are, and who would ask what
- [ ] The eval set (or a sample), with how you wrote it
- [ ] Baseline report and final report
- [ ] Every change you tried, with its effect on hit@1 and hit@3
- [ ] Answers from your LLM: how many right, refused, cited correctly
- [ ] What's trusted, who may read what, and why
- [ ] What still fails, and what you'd try next

## What to learn next

You've built every part of a RAG system by hand, so you can read anything below and know where it fits. Pick by what your capstone needs.

**Better retrieval**

- **Fine-tuning embedding models** on your own question-and-section pairs. Your eval set is the start of the training data. Read the [Sentence-BERT paper](https://arxiv.org/abs/1908.10084) for how these models are trained.
- **Late interaction**: [ColBERT](https://arxiv.org/abs/2004.12832) keeps one vector per token instead of one per chunk. More accurate than one vector, cheaper than a cross-encoder.
- **Dense retrieval from the start**: [DPR](https://arxiv.org/abs/2004.04906), the paper that made neural retrieval practical for question answering.
- **Benchmarks**: [BEIR](https://arxiv.org/abs/2104.08663) for retrieval and [MTEB](https://arxiv.org/abs/2210.07316) for embedding models. Leaderboards are a shortlist, never a decision: your eval set decides.

**Smarter generation**

- **Long context vs RAG**: models with huge context windows don't make retrieval obsolete. [*Lost in the Middle*](https://arxiv.org/abs/2307.03172) shows why where information sits in the prompt matters (Day 2).
- **Self-correcting RAG**: [Self-RAG](https://arxiv.org/abs/2310.11511) and [Corrective RAG](https://arxiv.org/abs/2401.15884) let the model decide when to retrieve and check what it retrieved, a step past Day 15's gate and Day 24's agent.
- **HyDE**, from Day 12: [the paper](https://arxiv.org/abs/2212.10496).

**Knowledge graphs and agents**

- [Microsoft's GraphRAG paper](https://arxiv.org/abs/2404.16130) for community summaries and global questions, the big version of Day 23.
- Agent frameworks and the Model Context Protocol specification at [modelcontextprotocol.io](https://modelcontextprotocol.io), to go further than Days 24 and 25.

**Evaluation**

- [RAGAS](https://arxiv.org/abs/2309.15217): reference-free metrics for the RAG triad (Day 17). Judge the judge before you trust it, as you did on Day 17.
- **Evaluation from real traffic**: sample real questions from your traces (Day 27), label them, and grow your eval set from what users actually ask.

**Security**

- The [OWASP Top 10 for LLM Applications](https://genai.owasp.org/), and [*Not what you've signed up for*](https://arxiv.org/abs/2302.12173), the paper that described indirect prompt injection (Day 28).

**Where it started**

- [*Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*](https://arxiv.org/abs/2005.11401) (Lewis et al., 2020): the paper that named RAG. After 30 days, you'll find it easy reading.

**Beyond documents**: RAG over **SQL databases** (text-to-SQL), over **code** (repositories, with a parser instead of a chunker), and over **conversations** (an assistant's long-term memory) use the same ideas: find the right context, give it to the model, check what comes back.

## 💻 Exercises: Day 30

### Level 1

1. Run `check` on the example project with `--k 5`. Which misses become hits, and what would a bigger `k` cost the LLM (Day 26)?
2. List both Day 7 and Day 15 as sources for the relevance gate question. Run `check` with the original evidence, then try the shorter phrase `don't call the LLM at all` that both lessons use. What changes in the scorecard?
3. Write tests for the scanner's "hidden characters" rule in `security.py`: emoji built with zero-width joiners (🧑‍⚖️, a family, a flag) must pass, and a zero-width space inside a word, a joiner at the start of a word and a byte order mark must be flagged.

### Level 2

1. **Query rewriting on the example.** Add Day 12's rewrite step to `Project.evaluate` as an option. Which of the 9 misses does it fix, and which does it break?
2. **Unanswerable questions.** Add an `unanswerable` file to the project format, and report how many the relevance gate (Day 15) would refuse at your threshold, without losing answerable ones.
3. **Answers in the report.** With your LLM, add `check --llm`: answer every eval question, grade it as Day 17 did, and add right answers, refusals and citation checks to `REPORT.md`.

### Level 3

1. **Your capstone**, from the section above, shared with the community.
2. **Learn from traffic.** Serve your project, collect traces and 👎 feedback for a week (Day 27), and turn the questions with bad answers into new eval items. How much did your eval set grow, and what did it find that your own questions didn't?
3. **Fine-tune.** Use your eval set's questions and sections to fine-tune a small embedding model. Measure it with `check` against the default model. Did it beat the reranker, or only the first stage?

Share your solutions in [`community-solutions/day-30/<your-username>/`](../community-solutions/README.md).

## Recap: 30 days

- **Week 1: foundations, by hand.** Load, chunk, embed, search, prompt, answer. And from Day 6, an eval set that turns "it seems better" into "31 of 33".
- **Week 2: better retrieval.** A vector database, filters, hybrid search, a reranker, query rewriting, parent sections. Each one measured, and some only helped some questions.
- **Week 3: answers you can trust.** Saying "I don't know", citations, evaluation and judges, follow-ups, tables, images, and a scorecard with a regression gate.
- **Week 4: production.** Frameworks once you know what they hide, graphs and agents when one search isn't enough, MCP, caching, tracing, security, and an API with CI.
- **Day 30: your documents.** The same pipeline, a new eval set, and the habit that matters more than any technique: **measure first, change one thing, read the failures.**

🎓 **You finished 30 Days of RAG.** You started with a question and a document. You end with a measured, traced, secured and deployable RAG system, and the judgement to know which parts your next project needs. Build your capstone, share it, and help the next learner in [Discussions](https://github.com/arfin-parween/30-Days-Of-RAG/discussions).

Want to give back? Translate a lesson, fix a mistake, or add an exercise solution: [CONTRIBUTING.md](../CONTRIBUTING.md).

---

<div align="center">

[← Day 29](../29_Day_Deploying_Your_RAG_App/README.md) · [🏠 Home](../README.md)

⭐ If this helped, star the repo so others can find it.

</div>
