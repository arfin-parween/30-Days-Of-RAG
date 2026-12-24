<div align="center">

# 30 Days of RAG: Day 10 · Hybrid Search (BM25 + Vectors)

[← Day 9](../09_Day_Metadata_and_Filtering/README.md) · [🏠 Home](../README.md) · [Day 11 →](../11_Day_Rerankers/README.md)

</div>

---

## 📔 Day 10

- [What you'll learn today](#what-youll-learn-today)
- [What embeddings miss](#what-embeddings-miss)
- [BM25, by hand](#bm25-by-hand)
- [A second eval set: exact terms](#a-second-eval-set-exact-terms)
- [Vector vs BM25](#vector-vs-bm25)
- [Combining them: Reciprocal Rank Fusion](#combining-them-reciprocal-rank-fusion)
- [Is hybrid better? Honestly: it depends](#is-hybrid-better-honestly-it-depends)
- [Ask My Docs v1.3](#ask-my-docs-v13)
- [Hybrid search in real databases](#hybrid-search-in-real-databases)
- [Hands-on](#hands-on)
- [Exercises](#-exercises-day-10)
- [Recap](#recap)

## What you'll learn today

1. See the kind of question embeddings get wrong: **names, codes and rare words**
2. Write **BM25**, the classic keyword search, in about 40 lines
3. Build a **second eval set** of questions that name a tool or a code
4. Combine vector search and BM25 with **Reciprocal Rank Fusion** (RRF)
5. Measure honestly where hybrid search helps, and where it **hurts**
6. Build **Ask My Docs v1.3** with hybrid search

⏱️ Time: about 1.5 hours. No new packages: BM25 is plain Python.

## What embeddings miss

One question has failed since Day 4: *"Is there a day with no meetings?"* The answer ("Quiet Friday: no meetings may be scheduled") is in the handbook, and the right chunk comes **10th** with vector search. Here's another:

```
Q: What is itdesk@zentrova.example for?
   0.707  zentrova_engineering_guide.md › Development Workflow
   0.654  zentrova_engineering_guide.md › Introduction
   0.636  zentrova_handbook.md › Introduction
```

The email address is written, letter for letter, in the handbook's Equipment section, and vector search doesn't find it in the top 10.

An embedding captures what a text is **about**. That's great for "How much time off do I get?" matching "27 days of paid annual leave". But an email address, a product code like `zl-1423`, or a made-up name like "Toggler" has no meaning the model learned in training. It's broken into word pieces, and the vector ends up close to anything vaguely technical.

The fix is decades old: **search for the words themselves**.

## BM25, by hand

[BM25](https://en.wikipedia.org/wiki/Okapi_BM25) scores a chunk by the question's words that appear in it. It's what search engines used before embeddings, and it still powers Elasticsearch and OpenSearch. All of it is in [`bm25.py`](code/ask_my_docs/bm25.py):

```python
score = sum over question words w of   idf(w) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avg_len))
```

Three ideas, one per part of the formula:

| Part | Idea | In plain words |
|------|------|----------------|
| **tf** | term frequency | A chunk that mentions "meetings" twice is a bit more relevant than one that mentions it once. `k1` makes the gain shrink: the tenth mention adds little. |
| **idf** | inverse document frequency | Rare words count more. "meetings" is in 1 of 34 chunks, "day" is in 9. |
| **len** | length normalization | Long chunks contain more words by chance, so they get a small penalty (`b`). |

[`1_bm25_by_hand.py`](code/1_bm25_by_hand.py) walks through it:

```
1. Tokenize: lowercase words, without stopwords
   'Is there a day with no meetings?'         -> ['day', 'no', 'meetings']
   'What is itdesk@zentrova.example for?'     -> ['itdesk@zentrova.example']

2. IDF: rare words count more (34 chunks)
   euros      in  7 chunks   idf 1.54
   day        in  9 chunks   idf 1.30
   no         in  5 chunks   idf 1.85
   meetings   in  1 chunks   idf 3.15
   toggler    in  1 chunks   idf 3.15

3. BM25 top 3 for 'Is there a day with no meetings?', and what each word added
    5.12  zentrova_handbook.md › Introduction        (day 1.06 + no 1.50 + meetings 2.56)
    3.34  zentrova_handbook.md › Expenses            (day 1.38 + no 1.96)
    2.59  zentrova_handbook.md › Security            (day 1.07 + no 1.52)

4. Vector search top 3 for the same question
   0.589  zentrova_engineering_guide.md › On-call
   0.584  zentrova_engineering_guide.md › Architecture
   0.574  zentrova_handbook.md › Leave and Holidays
```

BM25 gets it right at #1 (the handbook's first chunk contains the "Working Hours" section, with Quiet Friday), because "meetings" is a rare word and it's right there. Vector search sees "day off" and "no" and goes for on-call shifts and holidays.

Two details in the tokenizer matter more than they look:

- **Stopwords** ("is", "there", "a", "with") are removed. Without that, every chunk with "is" in it gets points.
- **Codes stay whole.** The regex keeps `zl-1423-fix-login` and `itdesk@zentrova.example` as one token. A tokenizer that split on `-` and `@` would search for "zentrova" and "example", which appear everywhere.

> 💡 BM25 has no idea what words mean. "vacation" doesn't match "annual leave", and "PTO" matches nothing. That's exactly where embeddings shine. The two methods fail in different places, which is why combining them works.

## A second eval set: exact terms

The Week 1 eval set was written in everyday language: "How many vacation days do I get?". Real users also type the names of things. So there's a new file, [`data/eval/exact_terms.jsonl`](../data/eval/exact_terms.jsonl), with 16 questions that each name a tool, code or term from the documents:

```
What is Toggler?
Where is Inkwell in Lisbon?
What does a branch name like zl-1423-fix-login mean?
What is itdesk@zentrova.example for?
What does Nit: mean in a review comment?
```

It's a separate file so the Week 1 numbers stay comparable with every earlier day. Keeping several small eval sets for different kinds of questions is a good habit: one big average hides which kind got worse.

## Vector vs BM25

[`2_vector_vs_bm25_vs_hybrid.py`](code/2_vector_vs_bm25_vs_hybrid.py) runs both eval sets with three retrievers:

```
Week 1 eval (33)
             hit@1  hit@3    MRR
   vector      79%    97%   0.88
   bm25        73%    82%   0.79
   hybrid      76%    91%   0.84

exact terms (16)
             hit@1  hit@3    MRR
   vector      81%    88%   0.86
   bm25        94%   100%   0.97
   hybrid      94%   100%   0.96
```

<p align="center">
  <img src="images/vector_bm25_hybrid.png" alt="Grouped bar chart of hit@3. Week 1 eval: vector 97%, BM25 82%, hybrid 91%. Exact terms: vector 88%, BM25 100%, hybrid 100%." width="780">
</p>

Each method wins on its own kind of question. BM25 is 15 points behind on everyday questions and 12 points ahead on questions with names. The questions where they disagree show why (the rank of the right chunk; `-` = not in the top 10):

```
   vector  bm25 hybrid  question
      #10    #1     #5  Is there a day with no meetings?
       #2     -     #3  What's the deadline for submitting a receipt?
       #2     -     #8  Where should I keep API keys and passwords for my service?
        -    #1     #1  What is itdesk@zentrova.example for?
       #4    #2     #3  What is a P2 incident?
```

"Deadline for submitting a receipt" has no word in common with "Expenses must be submitted within 47 days" except "submitting"/"submitted", which BM25 sees as different words. Vectors handle that easily.

## Combining them: Reciprocal Rank Fusion

You can't just add the two scores: a cosine similarity is between 0 and 1, a BM25 score can be 0.4 or 14. **Reciprocal Rank Fusion** ignores the scores and only uses the **ranks**:

```python
def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0) + 1 / (k + rank)
    return scores
```

A chunk at #1 in one list gets 1/61; at #10, 1/70. A chunk that appears in **both** lists gets both, so agreement is rewarded. The constant 60 comes from the [original paper](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf) and keeps a single #1 from dominating everything.

[`hybrid.py`](code/ask_my_docs/hybrid.py) takes the top 20 from Chroma and the top 20 from BM25, fuses them, and returns the top k. [`3_rrf_explained.py`](code/3_rrf_explained.py) shows the fusion for one question:

```
   Q: What is itdesk@zentrova.example for?
   vector  bm25     rrf  chunk
      #11    #1  0.0305  zentrova_handbook.md › Equipment
       #1     -  0.0164  zentrova_engineering_guide.md › Development Workflow
       #2     -  0.0161  zentrova_engineering_guide.md › Introduction
```

Equipment was 11th for vectors, but it's in both lists and first in one, so it wins: 1/71 + 1/61 = 0.0305.

Two practical details: the metadata filter from Day 9 is applied to **both** retrievers (`matches()` in `metadata.py` checks Chroma's `where` syntax in Python for BM25), and the score Ask My Docs shows is still the cosine similarity, so `--min-score` means the same as before.

## Is hybrid better? Honestly: it depends

On the exact-terms set, hybrid is as good as BM25 (100% hit@3). On the Week 1 set, it's **worse than vectors alone**: 91% against 97%. Here's what happens for one question that got worse:

```
   Q: Where should I keep API keys and passwords for my service?
   vector  bm25     rrf  chunk
       #1    #3  0.0323  zentrova_it_help.html › Introduction
       #3    #1  0.0323  zentrova_engineering_guide.md › Architecture
       #8    #2  0.0308  zentrova_engineering_guide.md › Development Workflow
       #6    #4  0.0308  zentrova_engineering_guide.md › Architecture
```

The right chunk was **#2 for vectors**, but BM25 didn't list it (it says "secrets", not "API keys"). Chunks that were mediocre in both lists collected points twice and pushed it down to #8. With only 34 chunks, almost every chunk shows up in both top-20 lists, so this happens a lot.

Can tuning fix it? `3_rrf_explained.py` tries a lower BM25 weight and fewer candidates:

```
                                       Week 1 (33)     exact terms (16)
                                  hit@1 hit@3  MRR     hit@1 hit@3  MRR
   vector only                    79%   97%  0.88     81%   88%  0.86
   hybrid, 10 each, bm25 x1.0     76%   94%  0.84     88%  100%  0.93
   hybrid, 10 each, bm25 x0.3     79%   94%  0.87     88%   88%  0.89
   hybrid, 20 each, bm25 x1.0     76%   91%  0.84     94%  100%  0.96
   hybrid, 20 each, bm25 x0.3     79%   91%  0.87     94%   94%  0.95
   bm25 only                      73%   82%  0.79     94%  100%  0.97
```

Every setting trades one set against the other; none beats vectors on Week 1 *and* BM25 on exact terms. Over all 49 questions together:

```
             hit@1  hit@3
   vector      80%    94%
   bm25        80%    88%
   hybrid      82%    94%
```

So hybrid is a little better overall, and much more **robust**: its worst case is far better than either method's worst case. That's why most production RAG systems use it. But notice how much the answer depends on the **mix of questions**. If your users mostly type product codes, hybrid is a big win; if they mostly ask in everyday words, it might be a small loss. You only know by measuring on questions like your users'.

> 💡 The damage hybrid does is in the ordering: the right chunk is usually still in the fused top 20, just not in the top 3. Tomorrow's **reranker** reads the question and each candidate together and re-orders them. Hybrid to find the candidates + a reranker to sort them is the most common retrieval setup in production.

## Ask My Docs v1.3

[`4_ask_my_docs.py`](code/4_ask_my_docs.py) uses hybrid search by default (`--search vector` gives you v1.2's behaviour). Every source shows where it came from:

```
📚 Ask My Docs v1.3 · data · recursive-500 · hybrid · k=3 · llama3.2
Loaded 4 documents
Synced 34 chunks: 0 added, 0 removed, 34 unchanged (0.1s)
Filter: {'status': {'$ne': 'archived'}}
Type a question, or :quit to exit.

❓ What is itdesk@zentrova.example for?
   sources (hybrid; ranks in the vector and BM25 lists):
     0.535 ███████████          V #11 B #1   zentrova_handbook.md › Equipment
     0.707 ██████████████       V #1 B  -    zentrova_engineering_guide.md › Development Workflow
     0.654 █████████████        V #2 B  -    zentrova_engineering_guide.md › Introduction

💬 It's the IT desk's address: if equipment is lost or stolen, email itdesk@zentrova.example within 24 hours [zentrova_handbook.md › Equipment].

❓ :search vector
   now searching with vector

❓ What is itdesk@zentrova.example for?
   sources (vector; ranks in the vector and BM25 lists):
     0.707 ██████████████       V #1 B  -    zentrova_engineering_guide.md › Development Workflow
     0.654 █████████████        V #2 B  -    zentrova_engineering_guide.md › Introduction
     0.636 █████████████        V #3 B  -    zentrova_handbook.md › Introduction

💬 I don't know based on the documents.
```

*(The sources are real output. The answers are examples; your model's wording will differ.)*

The sources are sorted by RRF, not by the cosine score on the left, so the bars aren't always in order. `:search` switches retrievers while chatting, and `:eval` now runs both eval sets.

## Hybrid search in real databases

You wrote BM25 by hand to understand it. In production you'd use a built-in version:

| Tool | Hybrid search |
|------|---------------|
| Elasticsearch, OpenSearch | BM25 is their core; vector search and RRF are built in |
| Qdrant, Weaviate, Milvus | Sparse + dense vectors, fused in one query |
| pgvector | Combine with PostgreSQL's full-text search in SQL |
| Chroma | Full-text filters with `where_document={"$contains": ...}`; check your version for sparse or BM25 search, or keep a separate keyword index like we did |
| [`rank_bm25`](https://github.com/dorianbrown/rank_bm25), [`bm25s`](https://github.com/xhluca/bm25s) | Python libraries, if you just need BM25 |

A newer alternative to BM25 is **learned sparse retrieval** (SPLADE and similar): a model that outputs keyword weights, including words that aren't in the text (so "vacation" can match "leave"). It needs a model and a database that supports sparse vectors. The fusion step is the same.

## Hands-on

From the repo root:

1. **BM25:** `python 10_Day_Hybrid_Search/code/1_bm25_by_hand.py`
2. **Compare:** `python 10_Day_Hybrid_Search/code/2_vector_vs_bm25_vs_hybrid.py`
3. **RRF and tuning:** `python 10_Day_Hybrid_Search/code/3_rrf_explained.py`
4. **Chat:** `python 10_Day_Hybrid_Search/code/4_ask_my_docs.py`. Ask "What is Toggler?" and "What is a P2 incident?", then `:search vector` and ask again. Run `:eval`.

## 💻 Exercises: Day 10

### Level 1

1. Run `1_bm25_by_hand.py` with "How many vacation days do I get per year?". Which words get any score, and why does BM25 still do fairly well on it?
2. Remove `"no"` from the question "Is there a day with no meetings?" and compare BM25's top 3. What does that tell you about short questions?
3. Explain in your own words why RRF uses ranks and not scores.

### Level 2

1. **Stemming.** Make the tokenizer cut common endings (`submitting`, `submitted` → `submit`), for example with a few rules or with NLTK's Porter stemmer. Does BM25's Week 1 score go up? Does the exact-terms score go down?
2. **Tune k1 and b.** Try `k1` in (0.9, 1.2, 1.5, 2.0) and `b` in (0.3, 0.75, 1.0) on both eval sets. How sensitive is BM25 to them on our data?
3. **Your own exact terms.** Add five questions to `exact_terms.jsonl` (product names, numbers, emails) and check them with `load_eval_set`. Which retriever handles them best?

### Level 3

1. **Score fusion.** Instead of RRF, normalize both score lists to 0..1 (min-max) and combine them as `alpha * vector + (1 - alpha) * bm25`. Sweep `alpha` from 0 to 1 and plot hit@3 on both sets. Is there an alpha that beats RRF?
2. **Query routing.** Write a small rule that sends questions with a code, an email or a capitalized made-up word to BM25 (or hybrid) and everything else to vectors. Does it beat always-hybrid on all 49 questions?
3. **At scale.** Use `bm25s` or OpenSearch to index 100,000 chunks from a public dataset, and compare BM25's speed with your hand-written version. Where does the hand-written one become too slow, and why?

Share your solutions in [`community-solutions/day-10/<your-username>/`](../community-solutions/README.md).

## Recap

- Embeddings capture meaning, so they miss **exact names, codes and rare words**. BM25 matches the words themselves, so it misses **paraphrases**.
- **BM25** = rare words count more (idf), repeats help a little (tf, k1), long chunks get a small penalty (b). Tokenization (stopwords, keeping codes whole) matters a lot.
- **RRF** fuses ranked lists using only ranks: `1 / (60 + rank)`, summed over lists.
- On our data, hybrid search won on exact terms (88% → 100% hit@3) but lost on everyday questions (97% → 91%). Overall it's a little better and much more robust.
- Keep **separate eval sets** for different kinds of questions, so a gain on one doesn't hide a loss on another.
- Filters must apply to every retriever, not just the vector one.

🎉 **Great work!** You've built a hybrid retriever from scratch. Tomorrow you'll add a **reranker**, which reads the question and each candidate together and fixes the ordering that RRF got wrong.

---

<div align="center">

[← Day 9](../09_Day_Metadata_and_Filtering/README.md) · [🏠 Home](../README.md) · [Day 11 →](../11_Day_Rerankers/README.md)

⭐ If this helped, star the repo so others can find it.

</div>
