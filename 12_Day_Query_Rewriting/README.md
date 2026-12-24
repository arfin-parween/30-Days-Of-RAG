<div align="center">

# 30 Days of RAG: Day 12 · Query Rewriting, Multi-Query and HyDE

[← Day 11](../11_Day_Rerankers/README.md) · [🏠 Home](../README.md) · [Day 13 →](../13_Day_Parent_and_Contextual_Retrieval/README.md)

</div>

---

## 📔 Day 12

- [What you'll learn today](#what-youll-learn-today)
- [Real users don't type eval questions](#real-users-dont-type-eval-questions)
- [Three ways to fix the question](#three-ways-to-fix-the-question)
- [Measuring without an LLM](#measuring-without-an-llm)
- [The results](#the-results)
- [Where the rewrite goes matters](#where-the-rewrite-goes-matters)
- [Ask My Docs v1.5](#ask-my-docs-v15)
- [When not to rewrite](#when-not-to-rewrite)
- [Hands-on](#hands-on)
- [Exercises](#-exercises-day-12)
- [Recap](#recap)

## What you'll learn today

Days 8 to 11 improved how we search. Today you'll improve **what** we search for:

1. Build an eval set of **messy questions**, the way people really type them
2. Use the LLM to **rewrite** a question, write **several variants** (multi-query), or write a **fake answer** to search with (HyDE)
3. Measure all three, reproducibly, without depending on any LLM's mood
4. Find out where in the pipeline the rewrite has to go when there's a reranker
5. Build **Ask My Docs v1.5**

⏱️ Time: about 1.5 hours. No new packages.

## Real users don't type eval questions

Look at the Week 1 eval set: "How many vacation days do I get per year?" Clean, complete, polite. Now look at what people type into a search box at work:

```
vacation??
my laptop got stolen what now
hi! quick one, I'm off to a conference in Berlin next month, how much can the hotel be?
baby on the way, how much time off do I get
the app where you put receipts in
how long till my pw expires
```

Greetings, abbreviations ("pw"), no keywords at all ("the app where you put receipts in"), or the right meaning in words the documents never use ("baby on the way" for parental leave). These 12 questions are in a new eval file, [`data/eval/messy_questions.jsonl`](../data/eval/messy_questions.jsonl).

How bad is it? Hybrid search finds the right chunk at #1 for 9 of the 12 (75%). Modern embeddings cope with a lot. But "baby on the way" puts the parental leave section at **#7**: BM25 matches "time", "off" and "way" all over the documents, and RRF trusts it.

## Three ways to fix the question

Each costs one LLM call **before** retrieval. All three are in [`query.py`](code/ask_my_docs/query.py):

<p align="center">
  <img src="images/query_strategies.svg" alt="The question 'baby on the way, how much time off do I get' searched four ways. As typed, the right chunk is ranked 7th. Rewritten as 'How much parental leave do employees get?' it's first. Multi-query, with the question plus variants fused with RRF, puts it second. HyDE, searching with a made-up answer passage that even has the wrong number of weeks, puts it first." width="100%">
</p>

**1. Rewrite.** Ask the LLM for one clean, specific search query:

```
Rewrite the user's message as one clear, specific search query for a company's
internal documents (handbook, travel policy, IT help, engineering guide).
Keep every detail that matters (places, tools, numbers). Remove greetings and chit-chat.
Reply with the query only, on one line.
```

"Keep every detail that matters" is the important line. A rewrite that turns "hotel in Berlin" into "hotel limits" loses the one word that decides between 165 and 190 euros.

**2. Multi-query.** Ask for three differently-worded queries, search with all of them **plus the original**, and fuse the result lists with RRF (the same function as Day 10). If one wording misses, another may hit, and chunks found by several queries rise to the top.

**3. HyDE** (Hypothetical Document Embeddings, from [a 2022 paper](https://arxiv.org/abs/2212.10496)). Ask the LLM to write a short passage that *would* answer the question, and search with that passage. The idea: a question and its answer look different, but two passages about the same topic look alike, and our chunks are passages. The LLM doesn't know Zentrova's rules, so it **guesses the facts**, and that's fine. "16 weeks of paid parental leave" is wrong (it's 22), but it's in exactly the right neighbourhood of embedding space. The passage is only used to search; it never reaches the user.

The LLM's output is never trusted blindly. Empty replies, replies over 300 characters, numbered lists ("1. ...") and quotes are cleaned up or fall back to the original question. Try it with a small local model and you'll see why: some reply "Sure! Here is a search query: ...".

## Measuring without an LLM

Here's a problem: if the LLM writes the queries, the scores depend on which LLM you use, its temperature, and its mood that day. Your numbers and mine would never match.

So the eval file stores **hand-written** queries next to each question, in the style an LLM produces them:

```json
{"question": "the app where you put receipts in",
 "rewrite": "Which tool do I use to submit expenses and receipts?",
 "variants": ["How do I submit an expense claim?", "Where do I upload receipts?", "What is the expense reporting tool?"],
 "hyde": "Expenses are submitted through the company's expense management tool. Upload a photo of each receipt, ..."}
```

`QueryStore` takes the query generator as a parameter. Ask My Docs passes `llm_queries`, which calls your LLM; the measurement script passes `hand_written`, which reads the file. Everything after that (search, fusion, reranking) is the same code. This is a useful pattern for testing any LLM step: **separate "what the LLM produced" from "what we do with it"**, and test the second part with fixed inputs.

[`1_query_tour.py --hand`](code/1_query_tour.py) shows the queries and where the right chunk lands:

```
Q: the app where you put receipts in

   none     right chunk at #3
            → the app where you put receipts in

   rewrite  right chunk at #1
            → Which tool do I use to submit expenses and receipts?

   multi    right chunk at #1
            → the app where you put receipts in
            → How do I submit an expense claim?
            → Where do I upload receipts?
            → What is the expense reporting tool?

   hyde     right chunk at #1
            → Expenses are submitted through the company's expense management tool. Upload a photo of each receipt, choose t…
```

Without `--hand`, your own LLM writes them. Do that too: if your model's rewrites are much worse than the hand-written ones, that's worth knowing before you ship.

## The results

[`2_measure_strategies.py`](code/2_measure_strategies.py), on all 12 messy questions:

```
                              hybrid    rerank(transform(...))    transform(rerank(...))
strategy           hit@1 hit@3    ms         hit@1 hit@3    ms         hit@1 hit@3    ms
none                75%   92%    17          75%  100%   474          75%  100%   455
rewrite             92%  100%    20          75%  100%   494         100%  100%   499
multi               92%  100%    33          75%  100%   491         100%  100%  1841
hyde               100%  100%    27          83%  100%   514         100%  100%   668
```

*(The times leave out the LLM call that writes the queries, which adds roughly 0.3 to 2 seconds depending on your model.)*

Look at the first column first: with plain hybrid search, every strategy helps. hit@1 goes from 75% to 92% or 100%. Per question:

```
    none  rewrite  multi  hyde  question
      #7       #1     #2    #1  baby on the way, how much time off do I get
      #3       #1     #1    #1  the app where you put receipts in
      #2       #1     #1    #1  how long till my pw expires
      #1       #2     #1    #1  wifi for visitors
```

The rewrite made one question **worse**: "wifi for visitors" was #1 as typed and #2 after rewriting to "Which Wi-Fi network can visitors use?". Short keyword queries are often already good queries.

Twelve questions is a small set, so don't read too much into 92% vs 100%. The direction is clear, though: all three fix the questions that needed fixing.

## Where the rewrite goes matters

Now the middle column: **with a reranker, the rewrites stopped helping** (75% everywhere). What happened?

Our first attempt put the query transform inside the reranker: `RerankStore(QueryStore(HybridStore))`. The rewritten query found great candidates, and then the reranker sorted them against the user's **original, messy question**. With 20 of our 34 chunks as candidates, the right chunk was in the list either way. Finding candidates was never the problem; ordering them was, and the ordering still used the messy question.

Turn it around, `QueryStore(RerankStore(HybridStore))`, and the reranker reads the rewrite too. That's the last column: **100% for every strategy**. Here is the same question in the app, as typed and rewritten:

```
❓ baby on the way, how much time off do I get
     0.673 █████████████        R  -6.81 (was #1)  V #2  B #3        zentrova_handbook.md › Leave and Holidays
     0.704 ██████████████       R  -8.15 (was #7)  V #1  B  -        zentrova_handbook.md › Parental Leave
     0.626 █████████████        R  -9.27 (was #3)  V #9  B #1        zentrova_engineering_guide.md › On-call

❓ How much parental leave do employees get?
     0.781 ████████████████     R   5.94 (was #1)  V #1  B #1        zentrova_handbook.md › Parental Leave
     0.735 ███████████████      R   1.38 (was #2)  V #2  B #2        zentrova_handbook.md › Leave and Holidays
     0.638 █████████████        R  -3.53 (was #3)  V #4  B #5        zentrova_travel_policy.pdf › Daily Allowance · p. 2
```

The reranker's score for Parental Leave goes from −8.15 to **+5.94**. Same model, same chunk: it just finally knows what you're asking.

Two lessons that go beyond today:

- **The order of pipeline steps matters as much as the steps.** Each stage should see the best available version of its input.
- **Costs multiply.** Multi-query with the reranker outside means reranking 20 candidates for each of 4 queries: 1.8 seconds instead of 0.5. Rewrite gets the same accuracy at a quarter of the cost.

> 💡 Should HyDE's made-up passage go to the reranker? It worked here (100%), but the reranker is then judging chunks against a passage with **wrong facts**. With a numbers question ("Is the limit 160 or 190?"), that could steer it towards the chunk that matches the made-up number. Rewrite is the safer choice to combine with a reranker.

## Ask My Docs v1.5

[`3_ask_my_docs.py`](code/3_ask_my_docs.py) adds `--query none|rewrite|multi|hyde` (default `none`, so v1.5 behaves like v1.4 until you choose), with the transform outside the reranker. You see the queries it searched with:

```
📚 Ask My Docs v1.5 · data · recursive-500 · rewrite → hybrid + rerank · k=3 · llama3.2
Loaded 4 documents
Synced 34 chunks: 0 added, 0 removed, 34 unchanged (0.0s)
Filter: {'status': {'$ne': 'archived'}}
Type a question, or :quit to exit.

❓ baby on the way, how much time off do I get
   ✏️  How much parental leave do employees get?
   sources (rewrite → hybrid + rerank):
     0.781 ████████████████     R   5.94 (was #1)  V #1  B #1        zentrova_handbook.md › Parental Leave
     0.735 ███████████████      R   1.38 (was #2)  V #2  B #2        zentrova_handbook.md › Leave and Holidays
     0.638 █████████████        R  -3.53 (was #3)  V #4  B #5        zentrova_travel_policy.pdf › Daily Allowance · p. 2

💬 Primary caregivers get 22 weeks of fully paid parental leave, and secondary caregivers 9 weeks [zentrova_handbook.md › Parental Leave].
```

*(The rewrite and the answer are examples of what an LLM produces; the sources are the real retrieval results for that rewrite.)*

`:query multi` switches strategy while chatting. With `multi`, each source shows how many of the queries found it ("found by 3 of 4 queries"). One subtlety: the LLM writes the answer from the chunks and the **original** question, not the rewrite. The rewrite is only for searching.

## When not to rewrite

Query transformation isn't free, and it isn't always a win:

| Cost or risk | What to do |
|--------------|------------|
| An extra LLM call before every search (latency and money) | Use a small, fast model for rewriting; it's an easy task |
| The rewrite drops or changes a detail ("Berlin" → nothing) | Keep the original in the mix (multi-query does), and test with questions full of specifics |
| Clean questions get slightly worse ("wifi for visitors") | Only rewrite when it's needed, for example very short or very long questions |
| Hallucinated details in HyDE passages | Don't show them, don't rerank against them |
| Non-determinism: the same question searches differently each time | Temperature 0 (our `ask_with_usage` default), and log the rewritten query |

The most useful rewrite of all is coming on Day 18: in a conversation, "and in London?" means nothing on its own. Rewriting it as "What is the hotel limit per night in London?" using the chat history is what makes follow-up questions work.

## Hands-on

From the repo root:

1. **Tour, hand-written queries:** `python 12_Day_Query_Rewriting/code/1_query_tour.py --hand`
2. **Tour, your LLM:** `python 12_Day_Query_Rewriting/code/1_query_tour.py` and compare its queries with the hand-written ones
3. **Measure:** `python 12_Day_Query_Rewriting/code/2_measure_strategies.py`
4. **Chat:** `python 12_Day_Query_Rewriting/code/3_ask_my_docs.py --query rewrite`, then try `:query hyde` and `:query multi` on your own messy questions

## 💻 Exercises: Day 12

### Level 1

1. Add three messy questions of your own to `messy_questions.jsonl` (with a hand-written rewrite, variants and HyDE passage). Do they behave like the others?
2. Why does HyDE work even though the passage contains wrong facts? Explain in two sentences.
3. Run `1_query_tour.py` with your LLM. Did any rewrite lose an important detail?

### Level 2

1. **Rewrite only when needed.** Rewrite only questions with fewer than 4 words or more than 20. Compare hit@1 and the number of LLM calls with always rewriting.
2. **Rewrites for the clean set.** Write rewrites for 10 questions from the Week 1 eval set. Do clean questions get better, worse or stay the same?
3. **Decomposition.** "What's the hotel limit in London and who approves the trip?" needs two chunks from different sections. Ask the LLM to split such questions into sub-questions, retrieve for each, and give the LLM all the chunks. Measure with a check that *both* evidences are in the context.

### Level 3

1. **Your LLM vs hand-written.** Run `2_measure_strategies.py` with `llm_queries` instead of `hand_written`, five times. How much do the scores vary from run to run, and how close do they get to the hand-written ones?
2. **Rewrite with a small model.** Use a much smaller model for rewriting than for answering (for example a 1B model in Ollama). Does retrieval quality drop? How much latency do you save?
3. **Step-back prompting.** Instead of a more specific query, ask the LLM for a more *general* one ("What does the travel policy say about hotels?" for "Can I stay at the Ritz in Berlin?") and search with both. Measure it like the others.

Share your solutions in [`community-solutions/day-12/<your-username>/`](../community-solutions/README.md).

## Recap

- Real questions are messy: short, chatty, without the documents' words. Build an eval set that looks like them.
- **Rewrite** (one clean query), **multi-query** (several, fused with RRF) and **HyDE** (search with a made-up answer) each cost one LLM call before retrieval.
- With hybrid search, all three lifted hit@1 on 12 messy questions from **75% to 92–100%**.
- With a reranker, put the transform **outside** it, so the reranker sees the rewritten query: 75% → **100%**.
- Test LLM steps by **separating what the LLM produced from what you do with it**: hand-written queries make the measurement reproducible.
- Always validate LLM output, keep the original question in play, and remember that every LLM call adds latency.

🎉 **Nice!** Ask My Docs now understands sloppy questions. Tomorrow you'll go back to the chunks: retrieving small chunks but giving the LLM the bigger picture (**parent-document retrieval**), and giving every chunk the context it lost when it was cut out of its document (**contextual retrieval**).

---

<div align="center">

[← Day 11](../11_Day_Rerankers/README.md) · [🏠 Home](../README.md) · [Day 13 →](../13_Day_Parent_and_Contextual_Retrieval/README.md)

⭐ If this helped, star the repo so others can find it.

</div>
