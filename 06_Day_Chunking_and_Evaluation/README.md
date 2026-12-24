<div align="center">

# 30 Days of RAG: Day 6 · Chunking Strategies and Your First Eval Set

[← Day 5](../05_Day_Loading_Documents/README.md) · [🏠 Home](../README.md) · [Day 7 →](../07_Day_Review_Ask_My_Docs_v1/README.md)

</div>

---

## 📔 Day 6

- [What you'll learn today](#what-youll-learn-today)
- [Why chunk at all?](#why-chunk-at-all)
- [Five ways to chunk](#five-ways-to-chunk)
- [Your first eval set](#your-first-eval-set)
- [The scorecard](#the-scorecard)
- [Ask My Docs v0.6](#ask-my-docs-v06)
- [Hands-on](#hands-on)
- [Exercises](#-exercises-day-6)
- [Recap](#recap)

## What you'll learn today

So far we've split documents into one chunk per `##` section and hoped for the best. Today you stop hoping and start measuring:

1. See two real reasons big chunks fail: **truncation** and **dilution**
2. Build five chunkers: fixed-size, fixed-size with overlap, recursive, sections, and sections with a size cap
3. Write your **first evaluation set**: 33 questions, each with the text that answers it
4. Score every chunker with **hit rate@k** and **MRR**, and pick the winner with numbers instead of guesses

⏱️ Time: about 2 hours. No new packages. This is the most important day of Week 1: every later improvement is checked with the eval set you build today.

## Why chunk at all?

A chunk is the unit you embed, retrieve and paste into the prompt. Its size is a trade-off, and both extremes fail.

**Too big, reason 1: truncation.** Embedding models read a limited number of tokens. Our default model, `bge-small-en-v1.5`, reads **512 tokens** and silently ignores the rest. Today's sample has a new document, [`zentrova_engineering_guide.md`](../data/zentrova_engineering_guide.md), whose *Development Workflow* section is longer than that. Watch what happens when we add a sentence to the end of it:

```
'Development Workflow' section: 534 tokens (tiktoken count)

Add a sentence about pancakes to the short paragraph:
   similarity before vs after = 0.9927
Add a sentence about pancakes to the whole section:
   similarity before vs after = 1.0000
```

A similarity of exactly 1.0000 means the vector didn't change at all: the model never read the end of the section. The last paragraph says there is a production freeze from 18 December to 3 January. With one chunk per section, that fact is **invisible to search**.

**Too big, reason 2: dilution.** One vector has to summarize the whole chunk. A fact that's a small part of a big chunk barely moves it:

```
Q: Can I deploy over the Christmas holidays?
   vs the whole section (7 paragraphs): 0.523
   vs only the freeze paragraph:          0.672
```

**Too small:** a chunk that's cut mid-sentence loses its meaning (`"...London and Lisbon the limit is 190 euros p"`), and the LLM gets fragments without context.

The goal: chunks that are **small enough to be about one thing** and **big enough to make sense on their own**.

## Five ways to chunk

All five live in [`chunkers.py`](code/chunkers.py). Sizes are in characters (about 4 characters per token in English).

| Chunker | How it cuts | Good at | Bad at |
|---------|-------------|---------|--------|
| `fixed-300` | Every 300 characters | Simple, predictable size | Cuts words and sentences in half |
| `fixed-300-overlap-75` | Every 225 characters, each chunk 300 long | A fact cut at one boundary is whole in the neighbour | More chunks, repeated text |
| `fixed-1200` | Every 1,200 characters | Few chunks, lots of context | Diluted vectors, more tokens per answer |
| `recursive-500` | At headings, then paragraphs, lines, sentences, words, whichever keeps chunks under 500 | Natural boundaries without needing structure | Can join the end of one section to the start of the next |
| `sections` | One chunk per `##` section | Chunks match the author's structure | No size limit, so long sections get truncated |
| `sections-capped-1000` | Sections, but sections over 1,000 are split recursively, and each piece repeats the heading | Structure *and* a size limit | Needs headings to work well |

Here's where each one cuts the engineering guide, drawn to scale from the real chunkers:

<p align="center">
  <img src="images/chunk_boundaries.svg" alt="Five rows of chunks over the engineering guide. Sections makes one long chunk for Development Workflow whose last part is past the 512-token limit. The other chunkers make smaller chunks; fixed-size ones ignore section boundaries." width="100%">
</p>

The hatched part of the `sections` row is past the model's 512-token limit. That's where the Christmas freeze is written.

**Recursive splitting** is the most popular default (it's what LangChain's `RecursiveCharacterTextSplitter` does). The idea fits in one sentence: *try to cut at the biggest natural boundary; if a piece is still too big, cut it at the next smaller one.*

```python
SEPARATORS = [r"\n(?=## )", r"\n\n", r"\n", r"(?<=[.!?]) ", r" "]
#              headings      paragraphs lines  sentences    words
```

**Overlap** fixes the boundary problem with brute force: each chunk starts a little before the previous one ended. Run `2_see_the_chunks.py` and you'll see `fixed-300` cut the Berlin hotel rule in two, and `fixed-300-overlap-75` keep it whole.

## Your first eval set

Which chunker is best? Every blog post has an opinion. You need a **measurement** on **your** documents and **your** questions.

An evaluation set is a list of questions with known answers. Ours is [`data/eval/ask_my_docs_eval.jsonl`](../data/eval/ask_my_docs_eval.jsonl), one JSON object per line:

```json
{"question": "Can I deploy over the Christmas holidays?", "source": "zentrova_engineering_guide.md", "evidence": "production freeze from 18 December to 3 January"}
```

- **question**: written the way a user would ask, *not* copied from the document. "Christmas holidays" never appears in the guide.
- **source**: the file that answers it.
- **evidence**: a short piece of text that must be in a retrieved chunk for the answer to be possible.

Checking evidence text, instead of chunk ids, is what lets one eval set score every chunker: the chunks change, the evidence doesn't. And because a typo in the evidence would count as a retrieval failure forever, `load_eval_set` refuses to run if any evidence isn't found word for word in its document.

### Two metrics

For each question we find the **rank** of the first retrieved chunk that contains the evidence.

- **hit rate@k**: the share of questions whose evidence is somewhere in the top k. With k = 3, it answers "does the LLM even get a chance?"
- **MRR (mean reciprocal rank)**: the average of 1/rank (0 if not found in the top 10). It rewards ranking the evidence **first**: rank 1 scores 1, rank 2 scores 0.5, rank 3 scores 0.33.

Three questions with ranks 1, 3 and "not found" give hit@3 = 2/3 = 67% and MRR = (1 + 0.33 + 0) / 3 = 0.44.

These measure **retrieval only**. Whether the LLM then answers correctly is a separate question, and Day 17 measures it.

## The scorecard

```bash
python 06_Day_Chunking_and_Evaluation/code/3_evaluate_chunkers.py
```

```
33 questions · 4 documents · embeddings: BAAI/bge-small-en-v1.5

chunker                chunks  avg tok  max tok  hit@1  hit@3  hit@5    MRR
---------------------------------------------------------------------------
fixed-300                  42       61       77    82%    85%    85%   0.83
fixed-300-overlap-75       55       61       77    82%    94%    97%   0.89
fixed-1200                 13      196      272    58%    88%   100%   0.75
recursive-500              34       75      116    79%    97%    97%   0.88
sections                   28       91      534    79%    85%    91%   0.84
sections-capped-1000       33       78      205    82%    91%    97%   0.88
```

<p align="center">
  <img src="images/chunker_scorecard.png" alt="Bar chart of hit@3 and hit@1 per chunker. recursive-500 has the best hit@3 at 97 percent; fixed-1200 has the worst hit@1 at 58 percent." width="760">
</p>

What the numbers say (run with `--misses` to see every failed question):

1. **`sections` fails where we predicted.** It misses all three deployment questions (Friday deploys, the deploy cut-off time, the Christmas freeze). All three are answered in the second half of the long *Development Workflow* section: the freeze is past the 512-token limit, and the other two are diluted by everything else in the section. The freeze question isn't even in the top 10.
2. **`fixed-300` loses facts at boundaries.** Its 5 misses are exactly the 5 questions whose evidence was cut across two chunks, so no chunk could ever match. With **overlap**, every piece of evidence is whole in some chunk again and all 5 come back. Two other questions slip to rank 4 and 7, so the net gain is 85% → 94%.
3. **Big chunks find things but rank them badly.** `fixed-1200` reaches 100% at k=5, but puts the right chunk first only 58% of the time. With k=3 it also sends about 590 tokens of context per question, versus about 225 for `recursive-500`.
4. **`recursive-500` wins this eval set**: 97% hit@3 with small chunks. Ask My Docs v0.6 uses it as the default.

> ⚠️ **Read small eval sets with care.** With 33 questions, each question is worth 3 percentage points. A difference of one or two questions (91% vs 94%) is noise, not a result. A difference like 85% vs 97% is real. Grow your eval set over time: every time a real user's question goes wrong, add it.

> ⚠️ **Don't overfit to the eval set.** If you tune chunk sizes until the score is perfect on these 33 questions, you've learned about these 33 questions, not about chunking. Keep some questions aside that you never tune on (exercise below).

The habit you're building matters more than today's winner:

```mermaid
flowchart LR
    A[Change one thing] --> B[Run the eval set]
    B --> C{Better?}
    C -- yes --> D[Keep it]
    C -- no --> E[Revert it]
    D --> A
    E --> A
```

Every later day (hybrid search, rerankers, query rewriting) goes through this loop.

## Ask My Docs v0.6

[`4_ask_my_docs.py`](code/4_ask_my_docs.py) adds two things:

- **`--chunker`** to pick any chunker (`recursive-500` by default)
- **`:eval`** to score the current setup without leaving the chat

```
📚 Ask My Docs v0.6 · data · chunker: recursive-500 · model: llama3.2
Loaded 4 documents → 34 chunks
Indexed 34 chunks in 7.8s (saved to cache)
Type a question, :eval to score retrieval, or :quit to exit.

❓ :eval
   33 questions · hit@1 79% · hit@3 97% · MRR 0.88

❓ Can I deploy over the Christmas holidays?
   sources:
     0.650 █████████████        zentrova_engineering_guide.md › Development Workflow
     0.648 █████████████        zentrova_engineering_guide.md › Development Workflow
     0.647 █████████████        zentrova_handbook.md › Leave and Holidays

💬 No. There is a production freeze from 18 December to 3 January, and only
   urgent fixes approved by two staff engineers may be deployed.
```

(Retrieval and scores are real output. The answer is an example; your model's wording will differ.)

Now try the old chunker on the same question:

```bash
python 06_Day_Chunking_and_Evaluation/code/4_ask_my_docs.py --chunker sections
```

The top three sources are now Leave and Holidays, Remote Work and Office Pets. The freeze paragraph isn't retrieved, so the best the LLM can do is "I don't know based on the documents."

`:eval` uses the course's eval set, so it only works on the course's `data/` folder. To evaluate your own documents, write your own eval set (Level 2 exercise).

## Hands-on

Run from the repo root. Nothing new to install.

### Step 1: Why chunk size matters

```bash
python 06_Day_Chunking_and_Evaluation/code/1_why_chunk_size_matters.py
```

You'll see the truncation (1.0000) and dilution (0.523 vs 0.672) results from the top of this page. If you set `EMBED_BASE_URL` to use another embedding model, your numbers will differ: `nomic-embed-text` and OpenAI's models read thousands of tokens, so truncation won't show up with this document. Dilution still will.

### Step 2: See the chunks

```bash
python 06_Day_Chunking_and_Evaluation/code/2_see_the_chunks.py
```

```
=== fixed-300: 7 chunks ===
  ...
  [ 300 chars] «f a train journey takes less than 5 ho» … «on and Lisbon the limit is 190 euros p»
  [ 300 chars] «er night. Private rentals such as holi» … «and local transport. Meals are not par»
  ...
  The Berlin hotel rule is ❌ cut in two
```

Pass another file to see how each chunker handles it: `python 06_Day_Chunking_and_Evaluation/code/2_see_the_chunks.py data/zentrova_engineering_guide.md`

### Step 3: The scorecard

```bash
python 06_Day_Chunking_and_Evaluation/code/3_evaluate_chunkers.py --misses
```

Read the misses. For each one, decide: is it a **chunking** problem (the evidence was split or buried) or a **search** problem (the evidence was in a good chunk, but the question used different words)? Week 2 is about the second kind.

### Step 4: Ask My Docs v0.6

```bash
python 06_Day_Chunking_and_Evaluation/code/4_ask_my_docs.py
```

Run `:eval`, then try `:k 1` and `:eval` again to see hit@1.

## 💻 Exercises: Day 6

### Level 1

1. Run `3_evaluate_chunkers.py --misses`. Pick two misses and explain each one in a sentence.
2. Work out hit@1, hit@3 and MRR by hand for five questions with ranks 2, 1, not found, 4, 1. Then check your answer with the formulas in `evaluate.py`.
3. Add three questions of your own to the eval set, about any of the four documents. Run the scorecard again. Did the ranking of chunkers change?

### Level 2

1. **Tune it.** Add `recursive-300`, `recursive-800` and `sections-capped-600` to `CHUNKERS`. Which size is best for these documents? How much does the answer change between sizes?
2. **Your own eval set.** Write 15 questions for your own documents (from Day 5), with evidence, in a new `.jsonl` file. Point `load_eval_set` at it and score the chunkers. Is the winner the same as on the course data?
3. **Overlap for recursive.** Give `recursive` an `overlap` parameter: each chunk also gets the last sentence of the previous chunk. Does it help hit@3?

### Level 3

1. **Hold-out set.** Split the eval set into a *dev* half (tune on it) and a *test* half (only look at it once at the end). Tune the chunk size on dev. Is the best size also best on test?
2. **Semantic chunking.** Embed every sentence and start a new chunk wherever the similarity between neighbouring sentences drops below a threshold. How does it compare on the scorecard? How much slower is indexing?
3. **Token-accurate sizes.** Our sizes are in characters. Rewrite `fixed_size` to cut by the *embedding model's* tokens (see how [`make_day06_visuals.py`](../assets/scripts/make_day06_visuals.py) uses the model's own tokenizer). Guarantee that no chunk is ever truncated.

Share your solutions in [`community-solutions/day-06/<your-username>/`](../community-solutions/README.md). Adding good questions to the course's eval set is a great first pull request.

## Recap

- Chunks that are **too big** get truncated (the model stops reading at 512 tokens) and diluted (one vector, many topics). Chunks that are **too small** lose context and cut facts in half.
- **Fixed-size** chunking is simple but blind; **overlap** repairs cut facts; **recursive** splitting cuts at natural boundaries; **section-based** chunking follows the author's structure but needs a **size cap**.
- An **eval set** is questions + the source + evidence text. Matching evidence, not chunk ids, lets one eval set score every chunker.
- **hit rate@k** asks "is the answer in the top k?" **MRR** asks "how close to the top is it?"
- On our data, `recursive-500` wins (97% hit@3), and `sections` misses facts at the end of long sections, exactly as predicted.
- Small eval sets are noisy. Don't over-read small differences, and don't tune until you've memorized the test.

🎉 **Great work!** You now measure instead of guess. Tomorrow is review day: you'll put everything from Week 1 together into **Ask My Docs v1**, with its first scorecard.

---

<div align="center">

[← Day 5](../05_Day_Loading_Documents/README.md) · [🏠 Home](../README.md) · [Day 7: Ask My Docs v1 →](../07_Day_Review_Ask_My_Docs_v1/README.md)

⭐ If this helped, star the repo so others can find it.

</div>
