<div align="center">

# 30 Days of RAG: Day 4 · Your First RAG Pipeline

[← Day 3](../03_Day_Embeddings_and_Similarity_Search/README.md) · [🏠 Home](../README.md) · [Day 5 →](../05_Day_Loading_Documents/README.md)

</div>

---

## 📔 Day 4

- [What you'll learn today](#what-youll-learn-today)
- [Putting the pieces together](#putting-the-pieces-together)
- [RAG in about 50 lines](#rag-in-about-50-lines)
- [Index once, query many times](#index-once-query-many-times)
- [Ask My Docs v0.4](#ask-my-docs-v04)
- [Hands-on](#hands-on)
- [Choosing k](#choosing-k)
- [Exercises](#-exercises-day-4)
- [Recap](#recap)

## What you'll learn today

For three days you've built the parts. Today they become one pipeline:

1. Join semantic search (Day 3), the prompt template (Day 2) and an LLM into a working RAG system
2. Split the work into an **index** step that runs once and a **query** step that runs for every question
3. Save the index to disk so you don't re-embed every time
4. Ship **Ask My Docs v0.4**: a terminal app that answers questions about any Markdown file and shows its sources

⏱️ Time: about 1.5 hours. No new packages today.

## Putting the pieces together

| Version | Day | What it added |
|---------|-----|---------------|
| v0.1 | [Day 1](../01_Day_Introduction_to_RAG/README.md) | Keyword retrieval, one section, a bare prompt |
| v0.2 | [Day 2](../02_Day_Tokens_Context_Windows_and_Prompting/README.md) | A grounded prompt template with an "I don't know" rule |
| v0.3 | [Day 3](../03_Day_Embeddings_and_Similarity_Search/README.md) | Semantic search with embeddings |
| **v0.4** | **Today** | **One pipeline, a saved index, an interactive app with sources** |

Here's what happens when you ask a question:

```mermaid
sequenceDiagram
    actor U as You
    participant A as Ask My Docs
    participant E as Embedding model
    participant I as Index (matrix)
    participant L as LLM

    Note over A,I: Startup: load the index from disk, or build it once
    U->>A: "Can I bring my kitten?"
    A->>E: embed the question
    E-->>A: 384 numbers
    A->>I: cosine similarity with every chunk
    I-->>A: top-k chunks + scores
    A->>L: system rules + context + question
    L-->>A: answer
    A-->>U: answer + sources + timing
```

## RAG in about 50 lines

[`1_rag_in_50_lines.py`](code/1_rag_in_50_lines.py) is the whole pipeline in one file. Read it top to bottom. Every line maps onto a step you already know:

<p align="center">
  <img src="images/rag_anatomy.svg" alt="The core lines of the pipeline, grouped into index, retrieve, augment and generate" width="900">
</p>

Two small details are worth noticing:

- **We scale every vector to length 1** (`/ np.linalg.norm(...)`). After that, cosine similarity is just a dot product, so scoring all chunks is a single `matrix @ q`. Vector databases use the same trick.
- **We retrieve 2 chunks, not 1.** On Day 3 the kitten question scored Office Pets only a little above Expenses. Sending the top 2 gives the LLM a safety margin, and the prompt template tells it to ignore what doesn't help.

## Index once, query many times

Every RAG system has two halves:

| | Index | Query |
|---|---|---|
| **When** | Once, and again when documents change | Every question |
| **Steps** | Load → split → embed → store | Embed question → search → prompt → LLM |
| **Speed** | Slow (embeds everything) | Must be fast |

In the 50-line version, the index is rebuilt on every run. That's fine for 9 sections but not for 9,000 pages. [`index.py`](code/index.py) fixes it by saving the vectors to `.cache/indexes/` as a `.npy` file.

The cache file name includes a **hash of the document text and the embedding model name**. If either changes, the hash changes and the index is rebuilt automatically. That avoids the classic bug where an old index answers questions about a document you've since edited.

```
📄 Ask My Docs v0.4 · zentrova_handbook.md · model: llama3.2
Indexed 9 chunks in 3.8s (saved to cache)       ← first run
Loaded index from cache (9 chunks)              ← every run after that
```

On Day 8 you'll swap this `.npy` file for a real vector database. The idea stays the same.

## Ask My Docs v0.4

[`2_ask_my_docs.py`](code/2_ask_my_docs.py) is a small terminal app built on `index.py`:

```
📄 Ask My Docs v0.4 · zentrova_handbook.md · model: llama3.2
Loaded index from cache (9 chunks)
Type a question, or :quit to exit.

❓ Can I bring my dog to work?
   sources:
     0.707 ██████████████       Office Pets
     0.586 ████████████         Remote Work

💬 Yes. Dogs are welcome in the Lisbon office on Tuesdays and Thursdays,
   but each dog must be registered with the office manager.

   ⏱ retrieve 19 ms · generate 1.8 s · 290 prompt tokens
```

(Example output. Your model's wording and timings will differ.)

What it shows you, and why:

- **Sources with scores.** You can see *why* the model answered the way it did. If the answer is wrong, the sources tell you whether retrieval or generation failed. This is the most useful debugging habit in RAG.
- **Timing.** Retrieval takes milliseconds; generation takes seconds. When RAG feels slow, the LLM is almost always the reason.
- **Prompt tokens.** A rough cost signal (Day 2).

Commands while chatting:

| Command | What it does |
|---------|--------------|
| `:k 3` | Retrieve 3 chunks per question from now on |
| `:context` | Print the exact context sent with the last question |
| `:quit` | Exit |

## Hands-on

Run the scripts from the repo root. Make sure your LLM is running (see [Day 1 setup](../01_Day_Introduction_to_RAG/README.md#setup)).

### Step 1: The 50-line pipeline

```bash
python 04_Day_Your_First_RAG_Pipeline/code/1_rag_in_50_lines.py "Can I bring my kitten?"
```

```
Q: Can I bring my kitten?

  [0.562] ## Office Pets
  [0.524] ## Expenses

A: ...
```

The kitten question that failed on Day 1 now gets the right section, plus one extra for safety. Read the answer: does the model use the Office Pets text and ignore the Expenses text?

### Step 2: Ask My Docs

```bash
python 04_Day_Your_First_RAG_Pipeline/code/2_ask_my_docs.py
```

Ask at least five questions. Try `:context` after one of them, to see exactly what the LLM received. Then point it at your own Markdown file:

```bash
python 04_Day_Your_First_RAG_Pipeline/code/2_ask_my_docs.py --doc path/to/your_notes.md
```

Files with `##` headings are split into one chunk per section. Files without headings are split into paragraphs.

### Step 3: Compare pipelines

```bash
python 04_Day_Your_First_RAG_Pipeline/code/3_compare_pipelines.py
```

The same four questions go through three pipelines that differ only in retrieval. Here is what each one retrieved (real output; the LLM answers depend on your model):

| Question | No RAG | Keyword (Day 1) | Semantic (today) |
|----------|--------|-----------------|------------------|
| Can I bring my kitten? | nothing | Leave and Holidays, Parental Leave ❌ | **Office Pets**, Expenses ✅ |
| Can I bring my dog to work? | nothing | Remote Work, Leave and Holidays ❌ | **Office Pets**, Remote Work ✅ |
| How long do I have to file my expenses? | nothing | **Expenses**, Security ✅ | **Expenses**, Remote Work ✅ |
| Who is the CEO of Zentrova Labs? | nothing | Working Hours, Equipment | Working Hours, Security |

The last question is a trap: the handbook never names a CEO. Look at your answers:

- **No RAG** often invents a name.
- **Both RAG pipelines** should reply "I don't know based on the documents." If yours doesn't, your model is ignoring rule 2 of the prompt. That's a real failure to fix, and Day 15 is about exactly that.

## Choosing k

`k` is how many chunks you send. It's a trade-off:

| k too small | k too large |
|-------------|-------------|
| The right chunk may be ranked #2 and get cut | More tokens, cost and latency |
| Answers that need two sections fail | Irrelevant text can distract the model ("lost in the middle", Day 2) |

There's no universal best value. Start with **2 to 5**, then **measure** on your own questions. Day 6 gives you the tool to measure it: an evaluation set.

## 💻 Exercises: Day 4

### Level 1

1. Run `1_rag_in_50_lines.py` with five questions of your own. For each one, write down whether the right section was #1.
2. In Ask My Docs, ask a question and then run `:context`. Copy the exact prompt into your notes and label its parts: system rules, context, question.
3. In your own words: what's the difference between the index step and the query step, and why do we cache only the index?

### Level 2

1. Run `3_compare_pipelines.py` with `k=1` and then `k=4` (change the calls to `search` and `keyword_context`). Which questions change answer?
2. Ask a question that needs **two** sections to answer, for example *"If I work from Spain for a month, can I still take a Duvet Day?"* What `k` do you need to get a complete answer?
3. Run Ask My Docs on a Markdown file of your own (course notes, a project README). Ask 5 questions. Where does it do well, and where does it fail?

### Level 3

1. **Early refusal.** Add a `--min-score` option to Ask My Docs. If the best chunk scores below it, reply "I don't know based on the documents." **without calling the LLM**. Use the scores you've seen to choose a sensible default. What are the risks of setting it too high?
2. **Retrieval hit rate.** Write 10 questions with the section that *should* answer each one, for example `("Can I bring my kitten?", "Office Pets")`. Count how often that section is in the top-k for k = 1, 2 and 3. You've just built your first retrieval evaluation, which is the core of Day 6.
3. **Streaming.** Change `ask_with_usage` to stream the answer token by token (`stream=True` in the OpenAI client) so Ask My Docs prints words as they arrive. How does it change how fast the app *feels*?

Share your solutions in [`community-solutions/day-04/<your-username>/`](../community-solutions/README.md).

## Recap

- A RAG pipeline is **index** (load, split, embed, store) plus **query** (embed, search, prompt, generate).
- Normalized vectors turn cosine similarity into one fast matrix multiplication.
- Cache the index, and key the cache on the **document and the model**, so it rebuilds when either changes.
- **Show sources.** They tell you whether a bad answer came from retrieval or from generation.
- `k` trades recall against cost and focus. Measure it; don't guess.

🎉 **Congratulations!** You've built a working RAG system. Ask My Docs v0.4 can answer questions about any Markdown file. Tomorrow you'll teach it to read real-world documents: PDFs, web pages and more.

---

<div align="center">

[← Day 3](../03_Day_Embeddings_and_Similarity_Search/README.md) · [🏠 Home](../README.md) · [Day 5: Loading Documents →](../05_Day_Loading_Documents/README.md)

⭐ If this helped, star the repo so others can find it.

</div>
