<div align="center">

# 30 Days of RAG: Day 7 · Review: Ask My Docs v1

[← Day 6](../06_Day_Chunking_and_Evaluation/README.md) · [🏠 Home](../README.md) · Day 8 →

</div>

---

## 📔 Day 7

- [What you'll do today](#what-youll-do-today)
- [Week 1 in one page](#week-1-in-one-page)
- [Ask My Docs v1](#ask-my-docs-v1)
- [The v1 scorecard](#the-v1-scorecard)
- [Can a score threshold catch unanswerable questions?](#can-a-score-threshold-catch-unanswerable-questions)
- [Hands-on](#hands-on)
- [Week 1 quiz](#-week-1-quiz)
- [Mini-project](#-mini-project-ask-my-docs-for-your-documents)
- [What's next: Week 2](#whats-next-week-2)

## What you'll do today

Review day. Very little is new today; instead you'll pull Week 1 together:

1. Turn six days of scripts into **Ask My Docs v1**: a small, tidy package with one module per pipeline step
2. Run its first **full scorecard**: retrieval, answers, and whether it admits when it doesn't know
3. Test one popular idea, refusing when retrieval scores are low, and see why it fails
4. Check yourself with the Week 1 quiz, then build Ask My Docs for your own documents

⏱️ Time: about 1.5 hours, plus the mini-project. No new packages.

## Week 1 in one page

| Day | You learned | It lives in |
|-----|-------------|-------------|
| [1](../01_Day_Introduction_to_RAG/README.md) | LLMs don't know your data; RAG = retrieve, augment, generate | `llm.py` |
| [2](../02_Day_Tokens_Context_Windows_and_Prompting/README.md) | Tokens, context windows, a grounded prompt with an "I don't know" rule | `prompt.py` |
| [3](../03_Day_Embeddings_and_Similarity_Search/README.md) | Embeddings and cosine similarity find meaning, not just keywords | `embeddings.py` |
| [4](../04_Day_Your_First_RAG_Pipeline/README.md) | Index once, query many times; show your sources | `index.py`, `pipeline.py` |
| [5](../05_Day_Loading_Documents/README.md) | PDFs and web pages need cleaning; every loader returns a Document | `loaders.py`, `cleaning.py` |
| [6](../06_Day_Chunking_and_Evaluation/README.md) | Chunk size matters; measure it with an eval set | `chunkers.py`, `evaluate.py` |

## Ask My Docs v1

<p align="center">
  <img src="images/ask_my_docs_v1.svg" alt="Ask My Docs v1: an index lane (your files, loaders.py, chunkers.py, embeddings.py, index.py) and a query lane (question, retrieve, prompt.py, llm.py, answer) wrapped by pipeline.py, with evaluate.py and the scorecard checking both" width="100%">
</p>

Until now every day had its own copies of `llm.py`, `embeddings.py` and friends. v1 puts them in one package, [`code/ask_my_docs/`](code/ask_my_docs/):

```
07_Day_Review_Ask_My_Docs_v1/code/
├── ask_my_docs/
│   ├── config.py       every setting in one place (reads your .env)
│   ├── llm.py          talk to any OpenAI-compatible LLM
│   ├── prompt.py       the grounded prompt and the labelled context
│   ├── embeddings.py   text -> vectors
│   ├── index.py        the Index: build, cache, search
│   ├── loaders.py      files and web pages -> Documents
│   ├── cleaning.py     fix extracted text
│   ├── chunkers.py     Documents -> chunks
│   ├── pipeline.py     answer(): retrieve -> augment -> generate
│   └── evaluate.py     score retrieval, answers and refusals
├── 1_ask_my_docs.py    the chat app
├── 2_scorecard.py      the full scorecard
└── 3_score_threshold.py
```

Three design decisions are worth copying into your own projects:

- **One `config.py`.** Chunker, `k`, models and paths are set in one file, and the defaults are the ones the Day 6 scorecard picked (`recursive-500`, `k=3`).
- **One `answer()` function.** The chat app and the scorecard both call [`pipeline.answer()`](code/ask_my_docs/pipeline.py). If they had separate code, you'd be measuring something your users never see.
- **Every module does one job and is short.** Week 2 will replace `index.py` with a vector database and add hybrid search to retrieval. Because the steps are separate, each change touches one file.

The only new feature is `--min-score`: refuse without calling the LLM when the best chunk scores too low. It's off by default, and [below](#can-a-score-threshold-catch-unanswerable-questions) you'll see why.

## The v1 scorecard

The Day 6 eval set checked one thing: is the evidence in the retrieved chunks? A user cares about more than that. v1's scorecard checks three things:

| Question | How it's checked | Eval file |
|----------|------------------|-----------|
| **Retrieval:** is the evidence in the top k? | hit@k and MRR, as on Day 6 | `ask_my_docs_eval.jsonl` |
| **Answers:** is the answer right? | The reply contains an accepted answer, e.g. `"165"` | the same file, new `answer` field |
| **Refusals:** does it admit when it doesn't know? | The reply is "I don't know based on the documents." | `unanswerable.jsonl` (new, 8 questions) |

Each eval line now has a list of accepted answers:

```json
{"question": "What is the hotel limit in Paris?", "source": "zentrova_travel_policy.pdf",
 "evidence": "up to 165 euros per night", "answer": ["165"]}
```

And there are 8 questions the documents **can't** answer, such as *"Who is the CEO of Zentrova Labs?"* and *"Does Zentrova Labs offer dental insurance?"*. For these the only right reply is a refusal. A RAG app that answers them anyway is making things up, which is worse than saying nothing.

Run it:

```bash
python 07_Day_Review_Ask_My_Docs_v1/code/2_scorecard.py
```

```
Asking llama3.2 41 questions .........................................

┌─ Ask My Docs v1.0 scorecard ─────────────────────────────────
│ recursive-500 · k=3 · min_score=0.0 · BAAI/bge-small-en-v1.5
│ LLM: llama3.2
│
│ Retrieval (33 questions)
│   hit@1    79%    hit@3    97%    MRR 0.88
│
│ Answers (33 answerable questions)
│   correct               85%
│   refused wrongly        6%
│ Refusals (8 unanswerable questions)
│   said I don't know     75%
│
│ Cost: 440 prompt tokens and 1.7 s per answer
└────────────────────────────────────────────────────────────
```

(The retrieval rows are real output. The answer and refusal rows are an **example**: they depend on your LLM, so run the scorecard and compare your own numbers.)

How to read it:

- **Retrieval is the ceiling.** Answers can't be right more often than the evidence is retrieved (97%). Here retrieval misses one question, *"Is there a day with no meetings?"*: the handbook calls it a "Quiet Friday" and never says "a day with no meetings". Week 2 attacks exactly that kind of miss.
- **Wrong answers and wrong refusals are different bugs.** "Refused wrongly" means the evidence was in the context but the model said "I don't know". That's a generation problem, not a retrieval one. Run with `--details` to see every failure, labelled `retrieval`, `answer`, `refused` or `made up`.
- **The answer check is crude.** It looks for `"165"` in the reply, so it can't tell "165 euros" from "not 165 euros". It's good enough to compare versions of the same app. Day 17 replaces it with an LLM judge.
- **Small models make things up more.** If "said I don't know" is low, try a bigger model (`LLM_MODEL` in `.env`) and run again. Comparing models on your own eval set is far more useful than reading leaderboards.

Every run is saved as JSON in `.cache/scorecards/`. **Run it once now and keep the file**: it's your v1 baseline, and every change in Week 2 is measured against it.

## Can a score threshold catch unanswerable questions?

A popular trick: if the best chunk scores below some value, don't call the LLM at all, just say "I don't know". It's fast and free. Does it work? [`3_score_threshold.py`](code/3_score_threshold.py) checks the best-chunk score for all 41 eval questions. No LLM needed:

<p align="center">
  <img src="images/score_threshold.png" alt="Dot plot of the best retrieval score for 33 answerable and 8 unanswerable questions. The two groups overlap: unanswerable scores range from 0.54 to 0.74, answerable from 0.59 to 0.87." width="820">
</p>

```
                  min  median    max
answerable      0.589   0.737  0.873
unanswerable    0.541   0.642  0.744

What each threshold would do:
   min_score   unanswerable refused   answerable wrongly refused
        0.55               1 of 8                       0 of 33
        0.60               1 of 8                       1 of 33
        0.65               5 of 8                       4 of 33
        0.70               7 of 8                      10 of 33
```

The groups overlap. *"How many employees does Zentrova Labs have?"* scores **0.744**, higher than the median answerable question, because many chunks mention Zentrova Labs and employees. Any threshold that catches most made-up questions also throws away real ones: 0.65 refuses 4 answerable questions to catch 5 unanswerable ones.

The lesson: **a similarity score measures "about the same topic", not "contains the answer".** Deciding whether the context actually answers the question is a job for the LLM, guided by the prompt (Day 15), or for a reranker (Day 11). `--min-score` stays in v1 because a low threshold (around 0.55) is still useful for questions that are completely off-topic, such as "What's the weather today?".

## Hands-on

Run everything from the repo root.

### Step 1: Chat with v1

```bash
python 07_Day_Review_Ask_My_Docs_v1/code/1_ask_my_docs.py
```

It works like v0.6: `:eval`, `:docs`, `:k`, `:context` and `:quit`. Try a question the documents can't answer, then try the same question with `--min-score 0.65`:

```bash
python 07_Day_Review_Ask_My_Docs_v1/code/1_ask_my_docs.py --min-score 0.65
```

```
❓ What is the dress code?
   sources:
     0.541 ███████████          zentrova_engineering_guide.md › Development Workflow
     0.529 ███████████          zentrova_travel_policy.pdf › Flights and Trains · p. 1
     0.521 ██████████           zentrova_engineering_guide.md › Development Workflow

💬 I don't know based on the documents.

   ⏱ retrieve 21 ms · no LLM call (best score below 0.65)
```

### Step 2: Your baseline scorecard

```bash
python 07_Day_Review_Ask_My_Docs_v1/code/2_scorecard.py --details
```

This asks your LLM 41 questions. With Ollama on a laptop it takes a minute or two. If you only want the retrieval part (no LLM needed, a few seconds), add `--retrieval-only`.

### Step 3: Try the threshold

```bash
python 07_Day_Review_Ask_My_Docs_v1/code/3_score_threshold.py
```

Then run the scorecard with `--min-score 0.65` and compare it with your baseline. Which rows got better, and which got worse?

## 🧠 Week 1 quiz

Answer from memory first, then open the answer.

<details>
<summary>1. Why can't an LLM answer questions about the Zentrova handbook without RAG?</summary>

The handbook was never in its training data. The model either refuses or, worse, invents a plausible answer. RAG puts the relevant text into the prompt at question time.
</details>

<details>
<summary>2. What are the three steps of RAG, and which step does most of the work of getting the right answer?</summary>

Retrieve, augment, generate. Retrieval matters most: if the right text isn't in the context, the LLM can't use it (the "retrieval is the ceiling" rule).
</details>

<details>
<summary>3. Why did keyword search fail on "Can I bring my kitten?" on Day 1?</summary>

The handbook says "cats", not "kitten". No word in the question matched. Embeddings (Day 3) match by meaning, so "kitten" lands near "cats".
</details>

<details>
<summary>4. What does a cosine similarity of 0.45 between two texts tell you with our embedding model?</summary>

Not much on its own: with bge-small, even unrelated texts score around 0.45. Scores are only meaningful compared with each other (which chunk is closest?), not as absolute values. Today's threshold experiment shows the same thing.
</details>

<details>
<summary>5. Why do we scale every vector to length 1?</summary>

So cosine similarity becomes a plain dot product, and scoring every chunk is one matrix multiplication: <code>matrix @ q</code>.
</details>

<details>
<summary>6. What's in the index cache key, and what bug does that prevent?</summary>

A hash of the chunk texts, their source names and the embedding model name. If any of them change, the index is rebuilt, so you never search old vectors for a document you've edited (or vectors from a different model).
</details>

<details>
<summary>7. Name three things that go wrong when you extract text from a PDF.</summary>

Any three of: running headers and footers in the middle of the text, words hyphenated across lines, no real headings, sections split at page breaks, columns read in the wrong order, tables flattened, scanned pages with no text at all.
</details>

<details>
<summary>8. Why did one-chunk-per-section miss the Christmas freeze question?</summary>

The Development Workflow section is longer than 512 tokens, and the embedding model ignores everything after token 512. The freeze is in the last paragraph, so it was never embedded.
</details>

<details>
<summary>9. What's the difference between hit@3 and MRR?</summary>

hit@3 asks whether the evidence is anywhere in the top 3. MRR also rewards how high it's ranked: rank 1 scores 1, rank 2 scores 0.5, rank 3 scores 0.33.
</details>

<details>
<summary>10. Why match eval questions on evidence text rather than on chunk ids?</summary>

Chunk ids change every time you change the chunker. The evidence text doesn't, so one eval set can score every chunking strategy fairly.
</details>

## 🛠️ Mini-project: Ask My Docs for your documents

Make Ask My Docs useful for something you actually read:

1. **Pick 3 to 10 documents** you care about: course notes, a project's docs, a manual, the rules of your sports club. Use at least two formats (for example PDF and Markdown). Don't use anything private or confidential if you plan to share your results.
2. **Load and inspect them.** Run Day 5's `1_load_everything.py` on the folder and read the extracted text. Fix anything the loaders get wrong.
3. **Write an eval set** of at least 15 questions: 12 answerable (with source, evidence and accepted answers) and 3 that your documents can't answer. Put them in two `.jsonl` files in the same format as `data/eval/`.
4. **Score two chunkers** and keep the better one. Then run the full scorecard with your LLM.
5. **Share** what you built in [`community-solutions/day-07/<your-username>/`](../community-solutions/README.md): your eval files, your scorecard, and three sentences on what failed and why. Post it in [Discussions → Show and tell](https://github.com/arfin-parween/30-Days-Of-RAG/discussions) too, so others can learn from it.

To point the scorecard at your own files, change `DATA_DIR` and `EVAL_DIR` in [`config.py`](code/ask_my_docs/config.py), or copy them into the script.

## What's next: Week 2

Week 1 built a working app and a way to measure it. Week 2 makes retrieval better, and every day is checked against today's baseline:

| Day | Topic | The problem it solves |
|-----|-------|-----------------------|
| 8 | Vector databases | A `.npy` file doesn't scale to millions of chunks or support updates |
| 9 | Metadata and filtering | "Only search the travel policy", "only pages from 2026" |
| 10 | Hybrid search (BM25 + vectors) | Exact terms like `ZL-TRV-4471` or "Tunnelo" that embeddings blur |
| 11 | Rerankers | The right chunk is in the top 10 but not the top 3 |
| 12 | Query rewriting, multi-query and HyDE | Questions worded differently from the documents ("a day with no meetings") |
| 13 | Parent-document and contextual retrieval | Small chunks that lose the context around them |
| 14 | Review: comparing retrieval strategies | One scorecard, every technique, honest results |

## Recap

- **Ask My Docs v1** is one package with one module per step, a single `config.py`, and one `answer()` function shared by the app and the scorecard.
- The **scorecard** checks retrieval (hit@k, MRR), answers (accepted phrases) and refusals (questions the documents can't answer).
- **Retrieval is the ceiling** for answers. Wrong answers and wrong refusals are generation bugs, and the scorecard labels them separately.
- **Similarity scores measure topic, not answers.** A threshold can't separate answerable from unanswerable questions on our data.
- **Save your baseline.** From now on, every change is a comparison against it.

🎉 **Week 1 complete!** You've built a working RAG system from scratch, without a framework, and you can measure it. That's further than most RAG tutorials ever go. Take a break, do the mini-project, and see you in Week 2 for vector databases.

---

<div align="center">

[← Day 6](../06_Day_Chunking_and_Evaluation/README.md) · [🏠 Home](../README.md) · Day 8 (coming soon) →

⭐ If this helped, star the repo so others can find it.

</div>
