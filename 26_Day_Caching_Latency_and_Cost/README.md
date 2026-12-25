<div align="center">

# 30 Days of RAG: Day 26 · Caching, Latency and Cost

[← Day 25](../25_Day_RAG_over_MCP/README.md) · [🏠 Home](../README.md) · [Day 27 →](../27_Day_Observability_and_Tracing/README.md)

</div>

---

## 📔 Day 26

- [What you'll learn today](#what-youll-learn-today)
- [Where the time goes](#where-the-time-goes)
- [The reranker's candidates](#the-rerankers-candidates)
- [Exact caching](#exact-caching)
- [Semantic caching](#semantic-caching)
- [What an answer costs](#what-an-answer-costs)
- [Ask My Docs v2.5](#ask-my-docs-v25)
- [What can go wrong](#what-can-go-wrong)
- [Hands-on](#hands-on)
- [Exercises](#-exercises-day-26)
- [Recap](#recap)

## What you'll learn today

So far you've measured how **good** Ask My Docs is. Today you'll measure how **fast** and how **expensive** it is, and make it faster and cheaper without making it worse.

1. **Time every stage** of a search, and the cold start, to find where the milliseconds go
2. **Tune the slowest stage**: how many candidates the reranker reads, and what that does to quality
3. Build an **exact cache**, and make it safe with **cache keys** and a **document fingerprint**
4. Measure a **semantic cache** (reuse answers to similar questions) and learn why its threshold is a quality setting
5. **Count tokens** and turn them into a cost per 1,000 questions, and see where **prompt caching** helps
6. Ship **Ask My Docs v2.5**: a faster reranker setting, `--cache` and `--semantic-cache`

⏱️ Time: about 1.5 hours. No new packages.

## Where the time goes

You can't speed up what you haven't measured. [`stage_timer()`](code/ask_my_docs/cache.py) wraps the four functions where the work happens (embedding, vector search, BM25, reranking), adds up how long each one takes, and puts them back afterwards. Nothing in the pipeline has to know it's being timed. That's what a tracer does, and it's tomorrow's topic.

[`1_where_the_time_goes.py`](code/1_where_the_time_goes.py) times the cold start, then searches the 61 Week 1–2 questions with v2.5:

```
Cold start (once per process):
   import the libraries                3,818 ms
   load and describe 8 documents         167 ms
   load the embedding model            1,215 ms
   open the index (Chroma, BM25)         234 ms
   load the reranker                     420 ms
   total                               5,854 ms

One search, median of the 61 questions of Weeks 1-2:
   embed the question                    7.4 ms  ██
   vector search                         5.6 ms  █
   BM25 search                           0.2 ms
   rerank                                137 ms  ████████████████████████████████████
   everything else                       2.3 ms  █   (fusion, parent sections, Python)
   total                                 153 ms   (p90 195 ms)

What each answer sends to the LLM (prompt v3, k=3), in tokens (cl100k estimate):
   system prompt                        337   the same for every question
   sources (context)                    608   median
   whole prompt                         968   median (min 541, max 1,522)
```

What it tells you:

- **The reranker is about 90% of a search.** Embedding, vector search and BM25 together take about 13 ms. A cross-encoder reads every (question, candidate) pair through a transformer, so its cost grows with the number of candidates. That's the setting to look at first.
- **Cold start is 6 seconds, and mostly imports.** Loading Chroma, PyTorch and the models costs more than building the index. A server pays it once at startup (Day 25); a script pays it every time it runs. Keep the process alive, and load models once.
- **The LLM isn't in these numbers.** Add `--llm` to time generation with your own model. On a laptop, a local LLM usually takes seconds per answer, many times a whole search. That's why the caches below skip the LLM, not only the search.
- **Medians hide the slow cases**, so the p90 is printed too. Users remember the slow answers.

> These numbers come from a laptop CPU. Yours will differ: run the script on your machine before you tune anything.

## The reranker's candidates

Since Day 11, the reranker has read the top **20** candidates from hybrid search and picked the best. Is 20 the right number? [`2_rerank_candidates.py`](code/2_rerank_candidates.py) tries 0 to 40 on the same 61 questions:

```
reranker candidates      hit@1   hit@3   rerank ms   search ms   (medians)
no reranker              51/61   59/61           0          14
5                        56/61   59/61          66          81
10  (v2.5)               59/61   60/61         120         134
20  (v2.0-v2.4)          59/61   60/61         214         226
30                       59/61   60/61         321         338
40                       59/61   60/61         483         499
```

Ten candidates find exactly what twenty do, in about half the time. Before changing a default, check everything it could affect, not only the main metric. The same script runs the rest of the Day 21 scorecard with both settings:

```
The rest of the Day 21 scorecard                      20 (v2.4)   10 (v2.5)
   conversations · follow-ups: hit@1                 21/22  95%  21/22  95%
   conversations · all messages: hit@1               31/32  97%  31/32  97%
   tables · lookups: answer in the top chunk         21/24  88%  21/24  88%
   tables · whole-table questions: complete table      4/6  67%    4/6  67%
   images · image's section first                    14/16  88%  14/16  88%
   images · answer in the context                    16/16 100%  16/16 100%
```

No change anywhere, so **v2.5 sets `RERANK_CANDIDATES = 10`** in [`config.py`](code/ask_my_docs/config.py). Search goes from about 230 ms to 150 ms, with no cache involved.

![Left: search time for 0 to 40 reranker candidates, with hit@1 for each. 10 candidates reach 59/61 like 20, in 134 ms instead of 226 ms. Right: answers a semantic cache reuses at thresholds from 0.80 to 0.96, right and wrong. Wrong reuses fall to zero at 0.92, where only 6 of 71 paraphrases are reused.](images/rerank_and_semantic_cache.png)

> This is a small corpus with short sections, and answers that are usually in hybrid search's top 10. With more documents, or a weaker first stage, the reranker may need more candidates. **The sweep is the lesson, not the number 10**: re-run it on your own corpus and questions.

## Exact caching

The cheapest search is the one you don't run. People ask the same questions again and again ("How many vacation days do I get?"), so remember the answer.

```mermaid
flowchart LR
    Q["question"] --> A{"answer cache<br/>(exact, then semantic)"}
    A -- hit --> Done["answer<br/>no search, no LLM call"]
    A -- miss --> S{"search cache"}
    S -- hit --> L["LLM writes the answer"]
    S -- miss --> R["hybrid search → rerank<br/>→ parent sections"]
    R --> L
    L --> Done
    classDef c fill:#e8f1fc,stroke:#257de0,color:#1f2a37
    class A,S c
```

A cache is a dictionary, so the only hard part is **the key**: it has to include *everything the result depends on*, or the cache will serve a result that's no longer right. [`CachedIndex`](code/ask_my_docs/cache.py) wraps any index:

```python
def search(self, question, k=config.TOP_K, where=None):
    key = cache_key(normalize_question(question), k, where, self.version, self.base.mode)
    cached = self.cache.get(key)
    if cached is not None:
        return cached
    hits = self.base.search(question, k, where=where)
    self.cache.put(key, hits)
    return hits
```

- **The normalized question**: lowercase, punctuation and extra spaces removed, so *"How many vacation days do I get per year?"* and *"how many vacation days do i get per year"* share a key.
- **`k` and `where`**: the same question with a department filter is a different search.
- **The search mode**: a graph search and a plain search give different results.
- **`self.version`**, a **fingerprint** of the documents: one hash of every document's text.

The fingerprint is how the cache knows when to stop trusting itself. [`3_caches.py`](code/3_caches.py) runs the 61 questions through the cache twice, then edits the handbook:

```
1. Exact cache in front of search()

   the 61 questions              0/61 hits   median  141.727 ms
   the same 61 again            61/61 hits   median    0.025 ms
   lowercase, no punctuation    61/61 hits   median    0.023 ms
   normalized: 'How many vacation days do I get per year?' → 'how many vacation days do i get per year'

   edit the handbook (27 → 28 days of leave): fingerprint e9ba47dd7168ea00 → f6dc350ef46a1173
   the vacation question's cache key changes: 0c6ae7b1c99c… → fbc16ce9376b…, so the old answer can't be served
```

A hit costs **0.025 ms instead of 142 ms**, about 5,000 times faster. And when HR changes the leave policy, every key changes with the fingerprint, so nobody is told "27 days" after the handbook says 28. Without a version in the key, you'd have to remember to clear the cache by hand every time a document changes, and one day you'd forget.

> **Exact matches are rarer than you'd think.** Real users phrase things differently, and in a conversation the question changes with what came before. Measure your hit rate in production (`:cache` in the app) before you count on the savings.

## Semantic caching

An exact cache misses *"What's my annual leave allowance?"* even though it has the same answer as the vacation question. A **semantic cache** embeds each question and reuses a stored answer when a new question's embedding is close enough: cosine similarity above a **threshold**.

The threshold is a **quality setting**, not a performance one. Too low, and users get answers to questions they didn't ask. The second part of `3_caches.py` caches the 61 questions, then asks two kinds of questions:

- **71 paraphrases** of them (Day 12's messy rewrites and Day 18's standalone questions from conversations), which *should* get the cached answer.
- **Each of the 61 against the other 60** ("leave one out"), which should almost never reuse an answer, because most of them have different answers.

```
   71 paraphrases (should reuse)          61 questions vs the other 60 (mostly different answers)
   threshold    correct   wrong   miss          reused, right  reused, WRONG
   0.80              23      14     34                      6              2
   0.85              16       7     48                      4              1
   0.88              10       1     60                      4              0
   0.90               8       1     62                      2              0
   0.92               6       0     65                      2              0
   0.94               4       0     67                      2              0
   0.96               2       0     69                      0              0

   The most similar pairs with DIFFERENT answers (what a low threshold would confuse):
   0.851  'Can I deploy to production on a Friday?'  vs  "What's the latest time of day I can deploy?"
   0.837  "What's the latest time of day I can deploy?"  vs  'deploy friday?'
   0.815  'Can I deploy to production on a Friday?'  vs  'Can I deploy over the Christmas holidays?'

   The least similar paraphrases with the SAME answer (what a high threshold would miss):
   0.681  'How much parental leave do employees get?'  →  'baby on the way, how much time off do I get'
   0.686  'How much do engineers get paid for night pages?'  →  'got paged at 3am, do I get anything extra for that'
```

The two lists overlap, and that's the whole problem:

- Questions with **different answers** can be **0.85** similar: *deploy on a Friday* and *the latest time of day to deploy* are about the same thing, and answered by different sentences.
- Questions with **the same answer** can be only **0.68** similar: *parental leave* and *baby on the way*.

No threshold separates them. At 0.80 the cache answers 23 paraphrases right and **16 wrong** (14 paraphrases plus 2 others). Wrong answers drop to zero only at **0.92**, where just **6 of the 71** paraphrases are reused. A wrong cached answer is worse than a slow one: it skips retrieval, the citation checks and the refusal logic, and it looks just as confident.

So in v2.5 the semantic cache is **off by default**. If you turn it on, use a high threshold (0.92 here), measure it on your own questions first, and scope it carefully (next section). A stronger embedding model, or a reranker that checks the cached question against the new one, would make it safer, at a cost.

## What an answer costs

Latency is what the user feels; tokens are what you pay for. [`4_what_an_answer_costs.py`](code/4_what_an_answer_costs.py) counts the tokens each setup sends to the LLM (`tiktoken`'s `cl100k_base`, an estimate for other models) and multiplies them by a price:

```
Prices: $1.00 in, $4.00 out per million tokens (examples: use yours) · 80 output tokens per call (an assumption)

Ask My Docs v2.5, prompt v3    input tokens  cacheable prefix  $ / 1,000 questions
k=1                                     442              76%                 0.76
k=3  (default)                          968              35%                 1.29
k=6                                   1,320              26%                 1.64
agent, 2.9 calls (Day 24)             2,211              69%                 3.15
   cacheable prefix: the start of the prompt that's identical to a prompt sent before (v2: the system
   prompt, the same for every question; the agent: the system prompt plus the scratchpad it already sent)

What changes the bill, starting from k=3:
   an exact cache that answers 20% of questions        $   1.03  (-20%: hits cost nothing)
   k=1 instead of 3 (if quality allows)                $   0.76
   k=6 instead of 3                                    $   1.64
   the agent instead of one call                       $   3.15
   output tokens: 25% of the k=3 cost come from the reply, at these prices
```

> **The prices are examples, not any provider's real prices.** Pass yours with `--price-in` and `--price-out` (dollars per million tokens). A local LLM costs no money per token, but it costs time and hardware, which is the same trade in a different currency.

What to take from it:

- **Retrieved context is most of the prompt.** `k` is a cost setting as much as a quality setting: k=6 costs 27% more than k=3. Day 21's scorecard tells you whether the extra sections buy anything.
- **The agent costs about 2.4 times as much as one call**, because it makes 2.9 calls and each one re-reads the scratchpad. Day 24 showed when it's worth it.
- **Output tokens cost more per token**, so a model that rambles costs more. Prompt v3's "answer in a few sentences" is also a cost rule.
- **Prompt caching.** Many hosted LLM APIs can cache the **start** of a prompt (the "prefix") and charge less, and answer faster, when the next prompt starts the same way. That's the "cacheable prefix" column. For v2 it's only the system prompt (35% at k=3), because the sources come next and change with every question. **Put what never changes first** (system prompt, rules, examples) and what changes last (sources, question). The agent gains the most: 69% of its tokens repeat a prompt it already sent. Check your provider's documentation for how it works and what it costs: some do it automatically, some need you to mark the prefix, and most need a minimum prefix length.

## Ask My Docs v2.5

[`4_ask_my_docs.py`](code/4_ask_my_docs.py) is v2.3 (Day 24) with today's changes. v2.4 (Day 25) was the MCP server, which changed the package but not the app.

- **Search is about 40% faster**: the reranker reads 10 candidates.
- **`--cache`** puts an exact cache in front of search, and another in front of whole answers. An answer is reused only within the same **scope**: the filter, the prompt version, `k`, the LLM model, the search mode, the image setting and the documents' fingerprint. Change any of them and the old answer isn't served. Early refusals aren't cached, so a question refused today gets searched again tomorrow.
- **`--semantic-cache 0.92`** also reuses answers to similar questions, within the same scope. Off unless you ask for it.
- **`:cache`** shows how many searches and answers came from the cache.

```bash
python 26_Day_Caching_Latency_and_Cost/code/4_ask_my_docs.py --cache --semantic-cache 0.92
```

Here's a session, trimmed to the timing lines. (The answers came from a test LLM, so they aren't shown; your model writes its own.)

```
❓ Can I bring my dog to the office?
   ⏱ retrieve 185 ms (rerank 152 ms) · generate 0.3 s · 692 prompt tokens
❓ Can I bring my dog into the office?
   ⚡ from the cache (similar to 'Can I bring my dog to the office?' (0.99)): no search, no LLM call
❓ Can I bring my cat to the office?
   ⏱ retrieve 150 ms (rerank 134 ms) · generate 0.0 s · 685 prompt tokens
❓ :cache
   searches: 0/2 hits (0%) · answers: exact 0/3 hits (0%) · semantic 1 more at threshold 0.92
```

The second question is answered from the cache. The third differs by one word, and its similarity to the first is 0.87: below 0.92, so it gets its own search. That's good, because the handbook says dogs are welcome on Tuesdays and Thursdays and cats aren't allowed. At a threshold of 0.85, the cat owner would have been given the dog answer.

## What can go wrong

**Stale answers.** The classic caching bug: a document changes and the cache keeps serving the old answer. Put a document fingerprint (or an index version) in every key. If the documents change while the app runs, call `sync()`, which updates the fingerprint.

**Keys that miss a dependency.** If the key leaves out the filter, a user who searched only IT documents gets the answer cached for the whole company. Day 28 adds **access control**: then the user's permissions must be in the key too, or one user's cached answer leaks to another.

**Caching conversations.** *"What about part-time employees?"* means something different in every conversation. v2.5 caches the **standalone** question (after Day 18's rewrite), not the raw message.

**Caching mistakes.** A cached wrong answer is served to everyone who asks, at full speed. Don't cache refusals caused by errors, and give entries an expiry (a time to live) when the documents or the model change outside your control.

**Unbounded memory.** `ExactCache` keeps at most 10,000 entries and throws away the least recently used. A dictionary without a limit is a memory leak with a cache's name. In production, a shared cache such as Redis also lets several server processes share hits.

**Optimizing the wrong thing.** Making BM25 ten times faster saves 0.2 ms. Measure first.

## Hands-on

From the repo root:

1. **Where the time goes:** `python 26_Day_Caching_Latency_and_Cost/code/1_where_the_time_goes.py`. With an LLM running, add `--llm` to time generation as well.
2. **The candidate sweep:** `python 26_Day_Caching_Latency_and_Cost/code/2_rerank_candidates.py` (a few minutes)
3. **The caches:** `python 26_Day_Caching_Latency_and_Cost/code/3_caches.py`
4. **The bill:** `python 26_Day_Caching_Latency_and_Cost/code/4_what_an_answer_costs.py --price-in <yours> --price-out <yours>`
5. **The app:** run it with `--cache`, ask a question twice, then rephrase it, then type `:cache`.
6. **The chart:** `python assets/scripts/make_day26_visuals.py`

## 💻 Exercises: Day 26

### Level 1

1. Run script 1 three times. How much do the medians move between runs? What does that tell you about comparing two settings from one run each?
2. Run the sweep with 15 candidates. Is there a setting between 10 and 20 that's worth knowing about?
3. Add your own messy paraphrase of a cached question to the semantic test. At what similarity does it match?

### Level 2

1. **Time to live.** Give `ExactCache` a `ttl_seconds` setting: an entry older than that is a miss. Test it with a 2-second TTL.
2. **A disk cache.** Make `ExactCache` survive restarts by saving it to a file (JSON or `shelve`) under `.cache/`. What must you store with it so that a restart with changed documents doesn't serve old entries?
3. **Prompt order.** Print the v2 prompt and find everything that's the same for every question. Can you move more of it before the sources, to grow the cacheable prefix? Check that the Day 21 scorecard doesn't change.

### Level 3

1. **A safer semantic cache.** On a semantic hit, run the Day 11 reranker on the pair (new question, cached question) and reuse the answer only if it agrees. Re-run the threshold table: how many more correct reuses can you get with zero wrong ones, and what does the check cost?
2. **A better embedding model.** Re-run the semantic test with a larger embedding model than bge-small (Day 3). Do the same-answer and different-answer similarities separate better?
3. **Measure your provider.** If you use a hosted LLM with prompt caching, send the same v2 prompt twice and compare the reported cached tokens and the latency. Then try the agent's prompts from Day 24.

Share your solutions in [`community-solutions/day-26/<your-username>/`](../community-solutions/README.md).

## Recap

- **Measure before you optimize.** The reranker is about 90% of a search; the cold start is mostly imports; the LLM is slower than both.
- **10 reranker candidates** rank as well as 20 on every scorecard here, in about half the time, so **v2.5 uses 10**. Run the sweep on your own corpus.
- An **exact cache** turns 142 ms into 0.025 ms. Its key must include **everything the result depends on**, including a **fingerprint of the documents**, so a changed document can never serve a stale answer.
- A **semantic cache** reuses answers to similar questions, but similar isn't the same: with bge-small, wrong reuses reach zero only at **0.92**, where 6 of 71 paraphrases are reused. Its threshold is a quality setting.
- **Tokens are the bill**: retrieved context is most of the prompt, the agent costs about 2.4 times a single call, and **prompt caching** rewards prompts that start with what never changes.

🎉 **Great job!** Ask My Docs is faster, cheaper per question, and still as good as yesterday. But when an answer is slow or wrong in production, you won't have a script to tell you why. Tomorrow: **observability and tracing**, where every request leaves a trace of what it retrieved, what it sent and how long each step took.

---

<div align="center">

[← Day 25](../25_Day_RAG_over_MCP/README.md) · [🏠 Home](../README.md) · [Day 27 →](../27_Day_Observability_and_Tracing/README.md)

⭐ If this helped, star the repo so others can find it.

</div>
