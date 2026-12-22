<div align="center">

# 30 Days of RAG: Day 3 · Embeddings and Similarity Search

[← Day 2](../02_Day_Tokens_Context_Windows_and_Prompting/README.md) · [🏠 Home](../README.md) · [Day 4 →](../04_Day_Your_First_RAG_Pipeline/README.md)

<img src="images/semantic_search.gif" alt="Animation: a question is embedded, lands next to the pet sentences in meaning space, and the three nearest sentences are picked as context" width="760">

</div>

---

## 📔 Day 3

- [What you'll learn today](#what-youll-learn-today)
- [The problem with keywords](#the-problem-with-keywords)
- [What is an embedding?](#what-is-an-embedding)
- [Cosine similarity: measuring meaning](#cosine-similarity-measuring-meaning)
- [Semantic search in four steps](#semantic-search-in-four-steps)
- [Setup](#setup)
- [Hands-on](#hands-on)
- [When embeddings get it wrong](#when-embeddings-get-it-wrong)
- [Exercises](#-exercises-day-3)
- [Recap](#recap)

## What you'll learn today

1. What embeddings are and why they capture meaning
2. How cosine similarity compares two pieces of text
3. How to build semantic search over the handbook in plain numpy
4. How to *see* meaning space with a 2D plot
5. Where embeddings still fail (and what fixes it later)

By the end, the retriever from Day 1 gets a big upgrade: it will match by **meaning**, not by shared words.

⏱️ Time: about 1.5 hours.

## The problem with keywords

On Day 1 our tiny RAG matched questions to handbook sections by counting shared words. It broke on easy questions:

| Question | Keyword retriever picked | Should be |
|----------|--------------------------|-----------|
| Can I bring my **kitten**? | Leave and Holidays ❌ | Office Pets |
| Can I bring my **dog** to **work**? | Remote Work ❌ | Office Pets |

"Kitten" never appears in the handbook. "Cats" does, but to a word counter those are unrelated strings. We need a way to compare **meaning**.

## What is an embedding?

An **embedding** is a list of numbers (a vector) that represents what a piece of text means. An **embedding model** is trained on huge amounts of text so that sentences with similar meaning get similar numbers.

<p align="center">
  <img src="images/embedding_pipeline.svg" alt="A sentence goes into an embedding model, which outputs a vector of 384 numbers" width="820">
</p>

Key facts:

- **Fixed length.** Every text gets the same number of dimensions (384 for the model we use today), whether it's 3 words or 300.
- **Each number alone means nothing.** Meaning lives in the *pattern* across all of them.
- **Different models, different spaces.** Never compare vectors from two different models.

Think of a map: every sentence gets coordinates, and sentences about the same topic land in the same neighbourhood. A real embedding map has 384 dimensions instead of 2, but the idea is the same.

## Cosine similarity: measuring meaning

To compare two embeddings, we measure the **angle** between them:

<p align="center">
  <img src="images/cosine_similarity.svg" alt="Kitten and cats vectors point in nearly the same direction (small angle). Expenses points elsewhere (big angle)." width="820">
</p>

```python
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
```

- `np.dot(a, b)` multiplies the vectors element by element and adds it all up.
- Dividing by the lengths (`norm`) means only the **direction** counts, not the size.

> 💡 **Scores are relative.** With today's model, even unrelated sentences score around 0.45, while related ones score 0.55 to 0.75. Don't read 0.5 as "50% similar". Compare scores **with each other** and use the ranking.

## Semantic search in four steps

```mermaid
flowchart LR
    subgraph Index["Index (once)"]
        S[📄 Handbook sections] --> E1[Embed] --> M[(Matrix<br/>9 × 384)]
    end
    subgraph Query["Query (every question)"]
        Q[❓ Question] --> E2[Embed] --> C[Cosine vs<br/>every row]
        M --> C
        C --> T[🏆 Top-k sections]
    end
```

1. **Embed every section once** and stack the vectors into a matrix.
2. **Embed the question** with the *same* model.
3. **Score** the question against every row (one matrix multiplication).
4. **Return the top-k** sections.

That's the whole idea behind every vector database you'll meet on Day 8. They just do step 3 faster, for millions of rows.

## Setup

```bash
pip install -r requirements.txt   # adds numpy, fastembed, matplotlib
```

Today's code uses **fastembed** by default: a small open embedding model ([BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5)) that runs on your CPU. No GPU, no API key, no server. The first run downloads it (about 70 MB) into the repo's `.cache/` folder.

<details>
<summary><b>Prefer Ollama or OpenAI for embeddings?</b></summary>

Add these to your `.env` (see `.env.example`):

```bash
# Ollama: run `ollama pull nomic-embed-text` first
EMBED_BASE_URL=http://localhost:11434/v1
EMBED_API_KEY=ollama
EMBED_MODEL=nomic-embed-text
```

Scores and dimensions will differ from the examples below, but the lessons are the same. Groq doesn't offer embeddings, so Groq users can stay on the default.
</details>

## Hands-on

Run the scripts from the repo root.

### Step 1: Look at an embedding

```bash
python 03_Day_Embeddings_and_Similarity_Search/code/1_first_embedding.py
```

```
'Dogs are welcome in the office.'
  384 numbers: [-0.011, -0.032, +0.010, -0.011, +0.031, -0.011, ...]

'Zentrova Labs pays a home office allowance of 640 euros, claimable during your first 90 days.'
  384 numbers: [-0.054, +0.031, -0.048, -0.031, -0.010, -0.021, ...]
```

A 6-word sentence and a 16-word sentence both become 384 numbers.

### Step 2: Cosine similarity

```bash
python 03_Day_Embeddings_and_Similarity_Search/code/2_cosine_similarity.py
```

```
  0.576 █████████████████
        Can I bring my kitten?  <->  Cats are not allowed for allergy reasons.
  0.658 ████████████████████
        Can I bring my dog to work?  <->  Dogs are welcome in the office on Tuesdays.
  0.612 ██████████████████
        How many vacation days do I get?  <->  Employees receive 27 days of paid annual leave.
  0.449 █████████████
        How many vacation days do I get?  <->  Passwords must be at least 16 characters long.
  0.472 ██████████████
        Can I bring my kitten?  <->  Expenses must be submitted within 47 days.
```

"Vacation days" and "paid annual leave" share almost no words, yet they score well above the unrelated pair.

### Step 3: Semantic search vs keyword search

```bash
python 03_Day_Embeddings_and_Similarity_Search/code/3_semantic_search.py
```

```
Q: Can I bring my kitten?
   keyword  -> Leave and Holidays
   semantic #1 -> Office Pets        0.546 ███████████
   semantic #2 -> Expenses           0.515 ██████████
   semantic #3 -> Security           0.461 █████████

Q: Can I bring my dog to work?
   keyword  -> Remote Work
   semantic #1 -> Office Pets        0.704 ██████████████
   semantic #2 -> Remote Work        0.589 ████████████
   semantic #3 -> Leave and Holidays 0.547 ███████████
```

Both questions that broke Day 1 now find **Office Pets** first. Try your own:

```bash
python 03_Day_Embeddings_and_Similarity_Search/code/3_semantic_search.py "Who pays for my books?"
```

### Step 4: See meaning space

```bash
python 03_Day_Embeddings_and_Similarity_Search/code/4_plot_embeddings.py
```

This squashes 384 dimensions down to 2 with **PCA** (it keeps the two directions where the points spread out most) and saves `my_embedding_map.png`:

<p align="center">
  <img src="images/embedding_map.png" alt="Scatter plot: pet sentences, money sentences and laptop/security sentences form three clusters. The question 'Can I bring my kitten?' lands next to the pet cluster." width="820">
</p>

Three topics form three clusters, and the kitten question lands right beside the pets. Notice "Taxis are paid at night only" drifting toward the pets: squeezing 384 dimensions into 2 loses detail, so treat the plot as a sketch, not a measurement.

## When embeddings get it wrong

Look again at the kitten results: **Expenses** came second, with a score close to Office Pets. Embeddings are a big step up, but not magic:

| Weakness | Example | Fixed on |
|----------|---------|----------|
| Close scores between right and wrong answers | Kitten → Office Pets 0.546 vs Expenses 0.515 | Day 11 (rerankers) |
| Exact terms, codes and rare names | "What is Ledgerly?" | Day 10 (hybrid search) |
| Long sections blur together | One vector for a whole page | Day 6 (chunking) |
| Questions and answers are phrased differently | "Can I…?" vs a rule statement | Day 12 (query rewriting, HyDE) |

You now know the core of retrieval. The rest of Weeks 1 and 2 make it sharper.

## 💻 Exercises: Day 3

### Level 1

1. Run all four scripts. Which question in Step 3 has the **smallest gap** between the #1 and #2 result?
2. Add three pairs of your own to `PAIRS` in `2_cosine_similarity.py`: one near-synonym pair, one related pair, one unrelated pair. Do the scores come out in the order you expected?
3. In your own words: why can't you compare vectors from two different embedding models?

### Level 2

1. Ask `3_semantic_search.py` five questions that use **none** of the handbook's words (for example, "Am I allowed to bring my pooch?"). How many land on the right section?
2. Ask *"What is Ledgerly?"* Does semantic search find the Expenses section? Compare it with the keyword retriever. Which one wins here, and why?
3. Add a fourth topic to `TOPICS` in `4_plot_embeddings.py` (for example, "Remote work"). Does it form its own cluster?

### Level 3

1. Connect the pieces: replace `retrieve()` in Day 1's `4_tiny_rag.py` with `semantic_search()`, and use Day 2's prompt template. Ask 5 questions and compare the answers with Day 1. (This is exactly what Day 4 builds, so you'll get a head start.)
2. Many embedding vectors come out **normalized** (length 1). Check whether that's true for this model with `np.linalg.norm`. If it is, what does cosine similarity simplify to?
3. The bge model card recommends adding the prefix `"Represent this sentence for searching relevant passages: "` to *queries* (not documents). Try it in `semantic_search()`. Do the rankings or the gaps between scores change?

Share your solutions in [`community-solutions/day-03/<your-username>/`](../community-solutions/README.md).

## Recap

- An **embedding** turns text into a fixed-length vector that captures meaning.
- **Cosine similarity** compares the direction of two vectors. Use it to **rank**, not as a percentage.
- **Semantic search** = embed the documents once, embed the question, score every row, take the top-k.
- It fixes the synonym problem from Day 1, but close scores, exact terms and long sections still need work.

🎉 **Congratulations!** You've finished Day 3. Tomorrow you'll put embeddings, retrieval and your prompt template together and build your first real RAG pipeline.

---

<div align="center">

[← Day 2](../02_Day_Tokens_Context_Windows_and_Prompting/README.md) · [🏠 Home](../README.md) · [Day 4 →](../04_Day_Your_First_RAG_Pipeline/README.md)

⭐ If this helped, star the repo so others can find it.

</div>
