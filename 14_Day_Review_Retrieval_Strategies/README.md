<div align="center">

# 30 Days of RAG: Day 14 · Review: Comparing Retrieval Strategies

[← Day 13](../13_Day_Parent_and_Contextual_Retrieval/README.md) · [🏠 Home](../README.md) · [Day 15 →](../15_Day_Grounded_Prompts_and_I_Dont_Know/README.md)

</div>

---

## 📔 Day 14

- [Week 2 in one picture](#week-2-in-one-picture)
- [The scorecard](#the-scorecard)
- [What each technique is for](#what-each-technique-is-for)
- [What still fails](#what-still-fails)
- [Ask My Docs v1.6, the whole stack](#ask-my-docs-v16-the-whole-stack)
- [Lessons from Week 2](#lessons-from-week-2)
- [Week 2 project](#-week-2-project)
- [Recap](#recap)

## Week 2 in one picture

Week 1 built Ask My Docs and a way to measure it. Week 2 made retrieval better, one technique per day, and measured every step. Today you'll put all of it in one scorecard, see what each technique bought and what it cost, and look at the questions that still fail.

<p align="center">
  <img src="images/week2_ladder.png" alt="Horizontal bar chart of hit@1 on all 61 eval questions. Week 1 numpy index: 80%. Plus Chroma: 80%. Plus hybrid search: 80%. Plus reranker: 92%. Plus parents and contextual children: 97%. Plus rewriting messy questions: 98%. Retrieval time goes from 7 ms to about 220 ms, and context from about 1,100 to 3,000 characters." width="780">
</p>

⏱️ Time: about 1 hour, plus the Week 2 project.

## The scorecard

[`1_scorecard.py`](code/1_scorecard.py) climbs a ladder: each row adds one technique to the row above, on all three eval sets (61 questions):

```bash
python 14_Day_Review_Retrieval_Strategies/code/1_scorecard.py
```

```
Ask My Docs retrieval, k = 3. hit@1 per eval set, then all 61 questions together.

                                       Week 1  exact  messy    hit@1 hit@3     ms  context
                                         (33)   (16)   (12)       (all 61)
--------------------------------------------------------------------------------------------------
Week 1: numpy, vector, recursive-500      79%    81%    83%      80%   95%      7    1,092
+ vector database (Chroma)                79%    81%    83%      80%   95%      8    1,092
+ hybrid search (BM25 + RRF)              76%    94%    75%      80%   93%     10    1,093
+ reranker (top 20)                       94%   100%    75%      92%   98%    374    1,086
+ parents & contextual children           97%   100%    92%      97%   98%    219    3,019
+ rewrite (messy questions only)          97%   100%   100%      98%   98%    220    2,968

ms = median retrieval time per question; context = characters sent to the LLM (top 3, average)
```

*(The rewrite row uses the hand-written rewrites from Day 12, so it runs without an LLM. A real LLM adds its own time for writing the rewrite.)*

Read it row by row:

- **Chroma changed nothing**, and that was the point: same results, but incremental updates, metadata and filters (Day 8).
- **Hybrid search is a trade.** Exact terms jump from 81% to 94%, while everyday and messy questions drop. The overall number stays at 80%. Day 10's honest "it depends", now visible per eval set.
- **The reranker is the big step**: 80% → 92%, and it fixes most of the damage hybrid did to the ordering. It also makes retrieval about 40 times slower (7 → 374 ms).
- **Parents with contextual children** add another 5 points, and retrieval gets *faster*, because the reranker now reads 200-character children. The bill moves elsewhere: three times more text for the LLM.
- **Rewriting** only touches the 12 messy questions, and fixes the one that was left.

If you remember one thing from this table: **no single technique did it**, and two of them (Chroma, hybrid) did nothing for hit@1 on their own. Hybrid search found better candidates, and only the reranker turned that into better rankings. That's why you measure the whole pipeline, not each part in isolation.

> 💡 Day 9 isn't on the ladder because our eval set has no old documents in it. Its lesson still stands: with the 2024 travel policy in the index, hit@3 stayed at 97% while 4 of 7 travel questions sent outdated facts to the LLM. Some problems don't show up in a hit rate at all.

## What each technique is for

| Day | Technique | Fixes | Costs | Measured here | Reach for it when |
|-----|-----------|-------|-------|---------------|-------------------|
| 8 | Vector database | Re-embedding everything on every change; no metadata | A dependency; ~1 ms per query of overhead | Same quality, incremental updates | Documents change, or you need filters. Almost always. |
| 9 | Metadata filters | Old versions, other departments, other users' documents | Metadata to maintain; wrong filters hide answers | 4/7 → 0/7 travel questions with outdated chunks | Some documents must never be retrieved (archived, no permission) |
| 10 | Hybrid search | Names, codes, rare words | A keyword index; can hurt paraphrased questions | Exact terms 81% → 94% hit@1 | Users type product names, error codes, IDs |
| 11 | Reranker | Good candidates in the wrong order | 200–500 ms per question on a CPU | 80% → 92% hit@1 overall | You can afford the latency. The best single step. |
| 12 | Query rewriting | Messy, chatty, keyword-less questions | An LLM call before every search | Messy 75% → 100% (with the reranker reading the rewrite) | Questions come from real users, not engineers |
| 13 | Parents + context | Small chunks missing context; chunks that don't say what they're about | ~3× more tokens to the LLM | 92% → 97% hit@1 | Answers need surrounding text; sections are long |

The order matters when you add them to a real project. Start with what's cheap and safe (a vector database, filters for things that must never be retrieved, the free contextual prefix), then **build an eval set**, then add the expensive steps (reranker, rewriting, parents) one at a time and keep only those that move your numbers.

## What still fails

The scorecard says how often. [`2_what_still_fails.py`](code/2_what_still_fails.py) says why, for the v1.6 default setup (questions as typed):

```
Q: Where should I keep API keys and passwords for my service?
   answer is in: zentrova_engineering_guide.md  ("loaded at runtime from the company's secrets vault")
   #1 zentrova_it_help.html › Resetting your password  via "Reset your password yourself in the self-service p…"
   #2 zentrova_it_help.html › Guest Wi-Fi              via "Visitors can use the network called Zentrova-Guest…"
   #3 zentrova_handbook.md › Security                  via "Passwords must be at least 16 characters long. Eve…"

Q: the app where you put receipts in
   answer is in: zentrova_handbook.md  ("submitted within 47 days of purchase through the internal tool called")
   #1 zentrova_it_help.html › Introduction             via "# IT Help Centre Answers to the questions the IT d…"
   #2 zentrova_it_help.html › Reporting a phishing email via "If an email looks suspicious, do not click any lin…"
   #3 zentrova_handbook.md › Expenses                  via "Expenses must be submitted within 47 days of purch…"  <- has the answer
```

Two different problems:

1. **"API keys and passwords"** has failed since Day 10. The documents say "secrets", never "API keys", and the word "passwords" pulls in every password section. No retrieval trick fixes a vocabulary gap reliably. The practical fixes are a rewrite that adds synonyms, or **fixing the document**: one sentence like "Secrets (API keys, passwords, tokens) are never stored in code" would solve it. When retrieval keeps failing on one topic, look at the documents, not just the retriever.
2. **"the app where you put receipts in"**: "app" matches the IT page's "Open a ticket in the Helpdesk app". It's at #3, so the LLM still gets the answer. The rewrite from Day 12 ("Which tool do I use to submit expenses and receipts?") puts it at #1.

And remember what these numbers *don't* measure: whether the LLM uses the chunks well. A right chunk at #1 can still produce a wrong answer. That's Week 3.

## Ask My Docs v1.6, the whole stack

[`3_ask_my_docs.py`](code/3_ask_my_docs.py) is the same app as Day 13. Here's everything Week 2 added, from the outside in:

```python
index = QueryStore(                     # Day 12  rewrite the question       --query rewrite|multi|hyde
    ParentStore(                        # Day 13  children -> parent sections --no-parents
        RerankStore(                    # Day 11  cross-encoder, top 20      --no-rerank, --candidates
            HybridStore(                # Day 10  vectors + BM25 + RRF       --search vector|bm25|hybrid
                ChromaStore(            # Day 8   vector database, incremental sync
                    "children-200-contextual-of-sections")))))   # Day 13 chunker
# Day 9: every search gets where = combine(CURRENT_ONLY, --where, filters read from the question)
```

Every layer has the same three methods (`sync`, `search`, `search_many`), so any layer can be removed, swapped or measured on its own. That one design decision made this whole week possible: the scorecard never had to change.

```bash
python 14_Day_Review_Retrieval_Strategies/code/3_ask_my_docs.py                        # everything on
python 14_Day_Review_Retrieval_Strategies/code/3_ask_my_docs.py --query rewrite        # + rewriting (needs an LLM)
python 14_Day_Review_Retrieval_Strategies/code/3_ask_my_docs.py --no-parents --no-rerank --search vector   # ≈ Week 1
```

## Lessons from Week 2

1. **Measure every change**, including the "obvious" ones. Removing heading-only children (Day 13) looked like a fix and made things worse.
2. **Keep several eval sets.** Hybrid search was +13 points on exact terms and −8 on messy questions: one average would have hidden both.
3. **Look at the questions that moved**, not just the average. The reranker made one question worse (Day 11).
4. **Order matters.** A rewrite only helps the reranker if the reranker reads it (Day 12). Filters must apply to every retriever (Day 10).
5. **Count the costs too**: latency (the reranker), LLM calls (rewriting) and tokens (parents). The best setup is the one that's good enough at a cost you can pay.
6. **Some problems aren't in the retriever.** Outdated documents (Day 9) and vocabulary gaps (today) are fixed in the data.
7. **Never trust LLM output blindly.** Filters, rewrites and contexts written by an LLM are all validated before use.

## 🏗️ Week 2 project

Apply Week 2 to **your own documents** (the ones you used for the Week 1 project, or a new set):

1. **An eval set with three slices**: 15 everyday questions, 10 with names or codes from your documents, 10 written the way a hurried colleague would type them. Use the JSONL format from `data/eval/`.
2. **Your own ladder.** Copy `1_scorecard.py`, point it at your files and eval sets, and run the ladder. Which step helps most on *your* data? Does hybrid search help or hurt?
3. **Metadata.** Add a catalog for your documents with at least one field you'd filter on (team, date, product), and show one question where the filter changes the answer.
4. **Failure analysis.** Run `2_what_still_fails.py` on your data. For each failure, decide: retriever problem, question problem or document problem?
5. **Write it up** in a short README: your ladder table, your best setup, its cost, and one thing you'd fix in the documents.

Share it in [`community-solutions/day-14/<your-username>/`](../community-solutions/README.md). Comparing ladders across different document sets is the best way to learn which results are general and which were just Zentrova.

## Recap

- One scorecard, six steps: **80% → 98% hit@1** on 61 questions, from 7 ms to about 220 ms of retrieval and from 1,100 to 3,000 characters of context.
- The **reranker** was the biggest single step; **hybrid search** only paid off together with it; **parents + contextual children** added the last points and moved the cost from latency to tokens.
- Every Ask My Docs layer has the same interface, so each can be switched off, swapped and measured.
- What's left are a **vocabulary gap** (fix the document) and a **messy question** (rewrite it).
- Retrieval is now in good shape. Whether the LLM **uses** what it retrieves well is a different question, and it's next.

🎉 **Two weeks done!** You've built a retrieval pipeline that most production RAG systems would be happy with, and you can prove every part of it. **Week 3 is about the answers**: grounded prompts and saying "I don't know", citations, evaluating answers with an LLM as a judge, conversations, structured outputs and multimodal documents.

---

<div align="center">

[← Day 13](../13_Day_Parent_and_Contextual_Retrieval/README.md) · [🏠 Home](../README.md) · [Day 15 →](../15_Day_Grounded_Prompts_and_I_Dont_Know/README.md)

⭐ If this helped, star the repo so others can find it.

</div>
