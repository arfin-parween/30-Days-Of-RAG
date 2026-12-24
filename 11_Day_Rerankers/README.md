<div align="center">

# 30 Days of RAG: Day 11 · Rerankers

[← Day 10](../10_Day_Hybrid_Search/README.md) · [🏠 Home](../README.md) · [Day 12 →](../12_Day_Query_Rewriting/README.md)

</div>

---

## 📔 Day 11

- [What you'll learn today](#what-youll-learn-today)
- [Two kinds of models](#two-kinds-of-models)
- [Two-stage retrieval](#two-stage-retrieval)
- [Does it help? The scorecard](#does-it-help-the-scorecard)
- [Tuning: candidates and models](#tuning-candidates-and-models)
- [Ask My Docs v1.4](#ask-my-docs-v14)
- [Rerankers you can use](#rerankers-you-can-use)
- [Hands-on](#hands-on)
- [Exercises](#-exercises-day-11)
- [Recap](#recap)

## What you'll learn today

Yesterday hybrid search found the right chunks, but often put them in the wrong order. Today you'll fix the order:

1. Understand the difference between a **bi-encoder** (embeddings) and a **cross-encoder** (reranker)
2. Build **two-stage retrieval**: a fast first stage finds 20 candidates, a reranker picks the best 3
3. Measure it: the biggest jump in accuracy in the course so far, and what it costs in **latency**
4. Tune the number of candidates and compare reranker models
5. Build **Ask My Docs v1.4**

⏱️ Time: about 1.5 hours. No new packages: `fastembed` (Day 3) also runs rerankers. The default model is about 80 MB and downloads on first use.

## Two kinds of models

The embedding model from Day 3 is a **bi-encoder**: it reads the question and the chunk **separately** and turns each into a vector. A **cross-encoder** reads the question and the chunk **together** and outputs one number: how relevant this chunk is to this question.

<p align="center">
  <img src="images/bi_vs_cross_encoder.svg" alt="Left: a bi-encoder encodes the question and the chunk separately into two vectors and compares them with cosine similarity. Right: a cross-encoder reads question and chunk together and outputs one score. Bottom: two-stage retrieval, 34 chunks to hybrid search to 20 candidates to a reranker to the top 3 for the LLM." width="100%">
</p>

Reading them together matters. Inside the model, every word of the question can look at every word of the chunk, so it can tell that "a day with no meetings" is exactly what "no meetings may be scheduled" says. A bi-encoder has to squeeze each text into one vector before it ever sees the other. [`1_bi_vs_cross_encoder.py`](code/1_bi_vs_cross_encoder.py) compares them on the question that has failed since Day 4:

```
Q: Is there a day with no meetings?

   bi-encoder  cross-encoder  chunk
        0.539          -3.49  zentrova_handbook.md › Introduction
        0.574         -10.48  zentrova_handbook.md › Leave and Holidays
        0.544         -10.53  zentrova_engineering_guide.md › On-call
```

## Two-stage retrieval

So why not use a cross-encoder for everything? Because there's nothing to compute ahead of time. Chunk vectors are made once; a cross-encoder has to run again for **every (question, chunk) pair**, at question time:

```
The cost, for 34 chunks:
   bi-encoder:    embed all chunks once 1.7 s, then 27 ms per question
   cross-encoder: nothing to prepare, but 932 ms per question to score all 34 chunks
   With 1 million chunks the cross-encoder would need about 8 hours per question. Hence: rerank a short list only.
```

The answer is to use both: a fast first stage (yesterday's hybrid search) narrows thousands or millions of chunks down to about 20 **candidates**, and the reranker sorts only those. [`rerank.py`](code/ask_my_docs/rerank.py) does this in about 30 lines:

```python
candidates = first_stage.search_many(questions, 20, where)         # fast, finds candidates
for question, hits in zip(questions, candidates):
    scores = rerank_scores(question, [chunk.text for chunk, _ in hits])
    order = sorted(range(len(hits)), key=lambda i: -scores[i])[:k]  # slow, but only 20 pairs
```

Two consequences for the first stage:

- It now has to be good at **recall** (getting the right chunk into the top 20), not at ordering. Order is the reranker's job.
- Anything the first stage misses, the reranker can never find. That's one more reason to use hybrid search for the first stage: on a large collection it finds candidates that vectors alone would miss.

## Does it help? The scorecard

[`2_rerank_eval.py`](code/2_rerank_eval.py) runs both eval sets with four setups, one question at a time:

```
First stage: top 20 candidates. Reranker: Xenova/ms-marco-MiniLM-L-6-v2

                                Week 1 (33)          exact terms (16)   ms/question
                          hit@1 hit@3   MRR         hit@1 hit@3   MRR
vector                     79%   97%  0.88          81%   88%  0.86            15
hybrid                     76%   91%  0.84          94%  100%  0.96            12
vector + rerank            94%   97%  0.95         100%  100%  1.00           436
hybrid + rerank            94%   97%  0.95         100%  100%  1.00           442

Both sets together (49 questions)
   vector            hit@1  80%   hit@3  94%   MRR 0.87
   hybrid            hit@1  82%   hit@3  94%   MRR 0.88
   vector + rerank   hit@1  96%   hit@3  98%   MRR 0.97
   hybrid + rerank   hit@1  96%   hit@3  98%   MRR 0.97
```

**hit@1 goes from 82% to 96%.** On the exact-terms set, every question now has the right chunk at #1. Here are the questions the reranker moved:

```
     #3 -> #1   What's the deadline for submitting a receipt?
     #5 -> #1   Is there a day with no meetings?
     #3 -> #1   How far in advance must I book a business trip?
     #2 -> #1   Who has to approve an expensive trip?
     #3 -> #1   Can I stay in a holiday apartment on a business trip?
     #4 -> #2   Can I deploy over the Christmas holidays?
     #2 -> #1   How fast must I respond to a P1 incident?
     #8 -> -    Where should I keep API keys and passwords for my service?
     #3 -> #1   What is a P2 incident?
```

Two things to notice:

1. **One question got worse.** "API keys and passwords" went from #8 to out of the top 10. The answer says "Secrets are never stored in code", and this small reranker doesn't connect "API keys" with "secrets". Rerankers are better on average, not on every question. That's why you look at the questions that moved, not just the average.
2. **Vector + rerank and hybrid + rerank are identical here.** With 34 chunks, the top 20 contains almost everything, whatever the first stage. On a collection of 100,000 chunks, the first stage's recall would matter much more.

And the cost: **about 440 ms per question instead of 12**, on a laptop CPU. For a chat app that then waits a second or more for the LLM, that's usually worth it. For autocomplete, it isn't.

## Tuning: candidates and models

[`3_tuning_the_reranker.py`](code/3_tuning_the_reranker.py) turns the two knobs, on all 49 questions:

```
49 questions (both eval sets), hybrid first stage

1. How many candidates to rerank
   candidates    hit@1  hit@3  ms/question
   3               94%    94%           81
   5               96%    98%          130
   10              96%    98%          225
   20              96%    98%          434
   34              96%    98%          452

2. Which reranker (20 candidates)
   model                               hit@1  hit@3  ms/question
   Xenova/ms-marco-MiniLM-L-6-v2         96%    98%          427
   Xenova/ms-marco-MiniLM-L-12-v2        94%    98%         1129
   jinaai/jina-reranker-v1-tiny-en       88%    94%          556
   BAAI/bge-reranker-base                90%    98%         3014   (with --big; from an earlier run)
```

<p align="center">
  <img src="images/rerank_tradeoff.png" alt="Scatter plot of hit@1 against retrieval time per question. Vector and hybrid search without a reranker sit at about 80% and 12 to 15 ms. Hybrid plus reranker climbs with the number of candidates, reaching about 96% at a few hundred milliseconds." width="780">
</p>

(The chart comes from a separate run; laptop timings vary by tens of milliseconds between runs.)

**Candidates.** Time grows in step with the number of candidates, because every one is a model call. Accuracy doesn't: on our data, 5 candidates are as good as 20, at a third of the time. That's because the right chunk is almost always in hybrid search's top 5 already. On a large collection it won't be, so the usual advice is to start with 20 to 50 and lower it while the scorecard stays the same. (Rerank 34 candidates and you've reranked the whole collection; at that point the first stage doesn't matter at all.)

**Models.** The smallest model is the best one here, and the 1 GB `bge-reranker-base` is worse *and* 7 times slower. Bigger isn't automatically better: MiniLM was trained on short web-search questions, which is what our eval questions look like. On other data, in other languages, or with longer questions, the ranking could be completely different. This is exactly the kind of decision you make with a scorecard, not with a leaderboard.

## Ask My Docs v1.4

[`4_ask_my_docs.py`](code/4_ask_my_docs.py) reranks by default. Each source now shows the reranker's score (`R`), the rank it had before reranking, and its ranks in the vector (`V`) and BM25 (`B`) lists:

```
📚 Ask My Docs v1.4 · data · recursive-500 · hybrid + rerank · k=3 · llama3.2
Loaded 4 documents
Synced 34 chunks: 0 added, 0 removed, 34 unchanged (0.0s)
Filter: {'status': {'$ne': 'archived'}}
Type a question, or :quit to exit.

❓ Is there a day with no meetings?
   sources (hybrid + rerank):
     0.539 ███████████          R  -3.49 (was #5)  V #10  B #1       zentrova_handbook.md › Introduction
     0.574 ███████████          R -10.48 (was #2)  V #3  B #5        zentrova_handbook.md › Leave and Holidays
     0.544 ███████████          R -10.53 (was #13)  V #7  B  -       zentrova_engineering_guide.md › On-call

💬 Yes. Every second Friday of the month is a "Quiet Friday": no meetings may be scheduled, and Slack notifications are paused [zentrova_handbook.md › Introduction].

   ⏱ retrieve 705 ms (rerank 658 ms) · generate 1.9 s · 461 prompt tokens

❓ :rerank off
   now searching with hybrid

❓ Is there a day with no meetings?
   sources (hybrid):
     0.548 ███████████          V #6  B #2                           zentrova_handbook.md › Expenses
     0.574 ███████████          V #3  B #5                           zentrova_handbook.md › Leave and Holidays
     0.565 ███████████          V #5  B #3                           zentrova_handbook.md › Security

💬 I don't know based on the documents.
```

*(The sources are real output. The answers and the generate time are examples; your model's wording will differ.)*

Without the reranker, the Quiet Friday chunk isn't in the top 3 at all, and a well-grounded model has to say it doesn't know.

`:rerank off` switches back to v1.3 while chatting, so you can compare on your own questions. The cosine score on the left is kept on purpose: `--min-score` still means the same thing. Reranker scores are **logits**: their scale depends on the model, and only their order means something.

## Rerankers you can use

| Reranker | Runs | Good to know |
|----------|------|--------------|
| `Xenova/ms-marco-MiniLM-L-6-v2` | Locally (fastembed) | What we use. 80 MB, English, trained on web search queries |
| `BAAI/bge-reranker-base`, `bge-reranker-v2-m3` | Locally | Bigger and more accurate; v2-m3 is multilingual |
| `jinaai/jina-reranker-v2-base-multilingual` | Locally | Multilingual, long inputs |
| [`sentence-transformers`](https://www.sbert.net/docs/cross_encoder/usage/usage.html) `CrossEncoder` | Locally (PyTorch) | Any cross-encoder from Hugging Face, and GPU support |
| Cohere Rerank, Voyage, Jina (APIs) | Hosted | No model to run; you pay per search and send your chunks to them |
| An LLM as a reranker | Anywhere | Ask the LLM to rank the candidates. Flexible and slow; Day 17 uses an LLM as a judge in a similar way |

Pick one trained on data like yours (language, domain, question style), and measure: the scorecard is the only way to know.

## Hands-on

From the repo root (the first run downloads the reranker):

1. **Compare the models:** `python 11_Day_Rerankers/code/1_bi_vs_cross_encoder.py`
2. **Scorecard:** `python 11_Day_Rerankers/code/2_rerank_eval.py`
3. **Tune:** `python 11_Day_Rerankers/code/3_tuning_the_reranker.py` (add `--big` to also try `bge-reranker-base`, a 1 GB download)
4. **Chat:** `python 11_Day_Rerankers/code/4_ask_my_docs.py`. Ask "Is there a day with no meetings?", then `:rerank off` and ask again.

## 💻 Exercises: Day 11

### Level 1

1. In `1_bi_vs_cross_encoder.py`, try your own question and three chunks. Find a case where the cross-encoder is wrong.
2. Why can't you compute reranker scores ahead of time, like embeddings? Answer in two sentences.
3. With `--candidates 3`, what is the reranker still able to do, and what can't it do?

### Level 2

1. **Threshold on the reranker.** Plot the reranker's top score for the 49 answerable questions and the 8 unanswerable ones (`load_unanswerable()`). Is it a better "I don't know" signal than the cosine score from Day 7?
2. **Batching.** Rerank all 49 questions' candidates in one call instead of one call per question. How much faster is it per question? When could a real app batch like this?
3. **Truncation.** Our chunks are up to 500 tokens, and MiniLM reads at most 512 tokens of question + chunk. Rerank with chunks cut to 128 tokens. What happens to accuracy and speed?

### Level 3

1. **LLM reranker.** Ask your LLM to order the 20 candidates by relevance (send numbered snippets, ask for the numbers in order). Compare hit@1 and latency with the cross-encoder. Handle replies that aren't a valid list.
2. **Fix the regression.** The API keys question got worse. Try a bigger reranker, and contextual chunk prefixes (Day 13 preview: put the document title and section heading at the start of every chunk). Does either fix it without breaking others?
3. **Scale.** Using the Day 8 synthetic data idea, add 10,000 distractor chunks to the collection and compare `vector + rerank` with `hybrid + rerank`. Does the first stage start to matter?

Share your solutions in [`community-solutions/day-11/<your-username>/`](../community-solutions/README.md).

## Recap

- A **bi-encoder** embeds question and chunk separately: fast and precomputable, but they never see each other.
- A **cross-encoder** reads them together: more accurate, but it must run for every pair at question time.
- **Two-stage retrieval**: a fast first stage for recall (top 20), a reranker for precision (top 3).
- On our 49 questions, reranking lifted **hit@1 from 82% to 96%**, at about **440 ms** per question instead of 12 ms.
- Averages hide regressions: one question got worse. Always look at what moved.
- Reranker scores are logits; use their order, not their value, unless you calibrate them.

🎉 **Excellent!** Retrieval is now in very good shape. Tomorrow you'll work on the other side: the **question**. Users ask vague, short or multi-part questions, and you'll rewrite them before searching.

---

<div align="center">

[← Day 10](../10_Day_Hybrid_Search/README.md) · [🏠 Home](../README.md) · [Day 12 →](../12_Day_Query_Rewriting/README.md)

⭐ If this helped, star the repo so others can find it.

</div>
