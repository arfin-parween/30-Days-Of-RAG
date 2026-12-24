<div align="center">

# 30 Days of RAG: Day 13 · Parent-Document and Contextual Retrieval

[← Day 12](../12_Day_Query_Rewriting/README.md) · [🏠 Home](../README.md) · [Day 14 →](../14_Day_Review_Retrieval_Strategies/README.md)

</div>

---

## 📔 Day 13

- [What you'll learn today](#what-youll-learn-today)
- [The chunk-size dilemma, again](#the-chunk-size-dilemma-again)
- [Parent-document retrieval](#parent-document-retrieval)
- [Contextual retrieval](#contextual-retrieval)
- [The scorecard](#the-scorecard)
- [A surprise: headings matter](#a-surprise-headings-matter)
- [Ask My Docs v1.6](#ask-my-docs-v16)
- [Hands-on](#hands-on)
- [Exercises](#-exercises-day-13)
- [Recap](#recap)

## What you'll learn today

On Day 6 you picked one chunk size and lived with its trade-offs. Today you'll stop choosing:

1. **Parent-document retrieval**: search small chunks, but give the LLM the whole section they came from
2. **Contextual retrieval**: give every chunk the context it lost when it was cut out of its document, first with a free prefix, then with an LLM
3. Measure both on all 61 eval questions, including **how much text** each one sends to the LLM
4. Combine them, and get the best retrieval score of the course so far
5. Build **Ask My Docs v1.6**

⏱️ Time: about 1.5 hours. No new packages.

## The chunk-size dilemma, again

Day 6 showed the trade-off:

- **Small chunks** match questions precisely: a 200-character chunk about deployments is *about* deployments. But it often lacks the sentence next to it that holds the answer.
- **Big chunks** contain the whole story. But their embedding is an average of everything in them, so a 2,700-character section about "development workflow" is only vaguely about Christmas deployment freezes.

And there's a second problem: a chunk cut out of its document **loses its context**. "Being on call is paid. Engineers receive 180 euros..." never says it comes from Zentrova's engineering guide. "It must be removed within 60 days" doesn't say what "it" is.

Today's two techniques fix one problem each.

## Parent-document retrieval

Index small **children**, search them, then return their **parent**:

<p align="center">
  <img src="images/parent_document.svg" alt="A section called Development Workflow, 2,725 characters long, split into small children. The question 'Can I deploy over the Christmas holidays?' matches the child about deployments through Conveyor, which doesn't mention Christmas. The whole section is returned, and it contains the answer: a production freeze from 18 December to 3 January." width="100%">
</p>

The new chunker `children-200-of-sections` in [`chunkers.py`](code/ask_my_docs/chunkers.py) cuts each section into pieces of at most 200 characters. Each child stores its parent's id in its metadata (`{"parent": "zentrova_engineering_guide.md#1"}`), which Chroma keeps for us like any other metadata. [`parents.py`](code/ask_my_docs/parents.py) then does the swap:

```python
for child, score in base.search(question, k * 5):    # several children often share a parent
    pid = child.meta["parent"]
    if pid not in seen:
        seen.add(pid)
        top.append((parents[pid], score))             # the whole section, not the child
```

[`1_tour.py`](code/1_tour.py) shows it on a question that small chunks get wrong:

```
   Q: Can I deploy over the Christmas holidays?

   Small chunks (recursive-500), top 3:
     0.650  zentrova_engineering_guide.md › Development Workflow
     0.647  zentrova_handbook.md › Leave and Holidays
     0.535  zentrova_handbook.md › Parental Leave

   Children (200 chars, with the contextual prefix) searched, parents returned, top 3:
     0.655  zentrova_handbook.md › Leave and Holidays       330 chars   (child #1: "Full-time employees receive 27 days of paid annual leav…")
     0.649  zentrova_engineering_guide.md › Development Workflow  2725 chars   (child #2: "Deployments to production happen through Conveyor as we…")
     0.556  zentrova_handbook.md › Learning Budget          250 chars   (child #4: "Unused budget does not roll over.…")
```

The first list also has a "Development Workflow" chunk, but the **wrong** 500 characters of it: not the part with the freeze. With parents, the child about deployments pulled in the whole section, and the freeze rule came with it, even though that sentence was never a top match on its own.

The catch is visible in the same output: the LLM now gets 2,725 characters for that one source.

## Contextual retrieval

In 2024, Anthropic described [**contextual retrieval**](https://www.anthropic.com/news/contextual-retrieval): before indexing, put a short explanation of where the chunk comes from in front of it. That text gets embedded and indexed for BM25 together with the chunk.

**The free version** (`recursive-500-contextual`): put the document title and section heading in front. No LLM, no cost:

```
   before: Being on call is paid. Engineers receive an on-call bonus of 180 euros for every week they…
   after:  [Zentrova Labs Engineering Guide › On-call]
           Being on call is paid. Engineers receive an on-call bonus of 180 euros for every week they…
```

**The LLM version** (`recursive-500-llm-context`, in [`contextual.py`](code/ask_my_docs/contextual.py)): send the LLM the **whole document** and one chunk, and ask for one or two sentences that place the chunk in it:

```
   chunk:   New features are released behind feature flags, which are managed in a tool called Toggler…
   context: From the Development Workflow section of Zentrova Labs' engineering guide: how feature
            flags are managed with the Toggler tool, and the yearly production freeze.
```

*(Example only. Run `python 1_tour.py --llm` to see what your model writes.)*

The LLM version can say things no heading says ("the yearly production freeze"), which helps when headings are vague or missing (think of PDFs or web pages). But it costs **one LLM call per chunk, each sending the whole document**. For 34 chunks that's nothing; for 100,000 chunks it's a real bill, which is why the original article leans on prompt caching (the document part of the prompt is the same for every chunk of that document). `contextual.py` caches every result in `.cache/contextual/`, so re-indexing an unchanged chunk is free.

## The scorecard

[`2_compare_chunking_strategies.py`](code/2_compare_chunking_strategies.py) runs all 61 eval questions (Week 1 + exact terms + messy) with five strategies. Because bigger chunks "hit" more often just by containing more text, it also reports **context**: the average number of characters the top 3 send to the LLM.

```
61 questions (Week 1 + exact terms + messy), k = 3

                                                   hybrid                  hybrid + rerank
strategy                        hit@1 hit@3 context    ms        hit@1 hit@3 context    ms
recursive-500                   80%   93%   1,093    11      92%   98%   1,086   404   small chunks (Week 1 default)
recursive-500-contextual        82%   95%   1,222    11      92%   98%   1,251   437   same + '[document › section]' prefix
sections                        77%   95%   2,042    10      93%   97%   3,079  2308   one chunk per section (big)
parents                         82%   90%   2,315    11      93%   98%   2,749   193   search 200-char children, return sections
parents-contextual              87%   95%   2,632    11      97%   98%   3,019   242   same, children get the prefix
```

What it says:

- **The free prefix helps a little** without a reranker (80% → 82% hit@1, 93% → 95% hit@3) for about 12% more text. With the reranker, it makes no difference here.
- **Whole sections alone are not the answer.** Without the child trick, big chunks are the worst at hit@1 (77%), and they make the reranker 6 times slower (2.3 s): it has to read 2,700-character chunks.
- **Parents with contextual children win**: 87% hit@1 without the reranker, and **97% with it**, the best of the course so far (Day 11 was 92% on these 61 questions).
- **And it's fast.** With parents, the reranker scores the short children, not the long parents: 242 ms instead of 404. Search small, send big.
- **The price is context**: about 3,000 characters per question instead of 1,100. That's roughly 500 more tokens for every answer: more cost, a bit more latency, and more text the LLM has to read past. Day 15 looks at what that does to answers.

Our documents are small and well structured, with clear headings, so the gains are modest. Long documents with vague sections (contracts, manuals, transcripts) are where both techniques shine.

## A surprise: headings matter

The `parents` row has a story. The first version of `children()` produced children like this:

```
child 1: "## Leave and Holidays"
child 2: "Full-time employees receive 27 days of paid annual leave plus public holidays..."
```

Splitting at blank lines left the heading as a tiny child of its own. That looked like a bug, so we skipped heading-only children. hit@3 **dropped from 95% to 90%**. Those "useless" children were matching questions on the section title, then bringing in the whole section.

So the heading carries real signal. Instead of a separate heading child, we put the heading (and the document title) in front of **every** child: `children-200-contextual-of-sections`. That's the `parents-contextual` row, and it beat both.

The lesson goes beyond today: **check your "obvious fixes" with the scorecard too**. Removing the heading children was the right instinct and the wrong change, and only measuring showed it.

## Ask My Docs v1.6

[`3_ask_my_docs.py`](code/3_ask_my_docs.py) uses the winning setup by default: contextual children of sections, hybrid search, the reranker, then parents. The stack, from the outside in:

```python
index = QueryStore(                     # Day 12: rewrite the question (--query)
    ParentStore(                        # Day 13: children -> parent sections
        RerankStore(                    # Day 11: rerank the short children
            HybridStore(                # Day 10: vectors + BM25
                ChromaStore("children-200-contextual-of-sections")))))   # Days 8, 9, 13
```

```
📚 Ask My Docs v1.6 · data · children-200-contextual-of-sections · hybrid + rerank → parents · k=3 · llama3.2
Loaded 4 documents
Synced 91 chunks: 91 added, 0 removed, 0 unchanged (3.2s)
Filter: {'status': {'$ne': 'archived'}}
Type a question, or :quit to exit.

❓ Can I deploy over the Christmas holidays?
   sources (hybrid + rerank → parents):
     0.662 █████████████        via child #1                         zentrova_engineering_guide.md › Development Workflow
     0.655 █████████████        via child #5                         zentrova_handbook.md › Leave and Holidays
     0.564 ███████████          via child #6                         zentrova_engineering_guide.md › On-call

💬 No. There is a production freeze from 18 December to 3 January every year; only urgent fixes approved by two staff engineers may be deployed [zentrova_engineering_guide.md › Development Workflow].

   ⏱ retrieve 302 ms (rerank 250 ms) · generate 1.8 s · 1452 prompt tokens
```

*(The sources and retrieval time are real output. The answer and generate time are examples; your model's wording will differ.)*

Note the **1,452 prompt tokens**: v1.5 sent about 450 for the same question. `--no-parents` goes back to plain chunks (with `--chunker` to pick which). With parents on, `:eval` runs the same scorecard as before: 97% hit@1 on the Week 1 set, 100% on exact terms.

## Hands-on

From the repo root:

1. **Tour:** `python 13_Day_Parent_and_Contextual_Retrieval/code/1_tour.py` (add `--llm` to let your LLM write contexts for three chunks)
2. **Scorecard:** `python 13_Day_Parent_and_Contextual_Retrieval/code/2_compare_chunking_strategies.py` (indexes five chunkers the first time: a minute or two)
3. **Chat:** `python 13_Day_Parent_and_Contextual_Retrieval/code/3_ask_my_docs.py`, then compare with `--no-parents`. Watch the prompt tokens.

## 💻 Exercises: Day 13

### Level 1

1. Find a question where returning the parent section hurts: the section is long and the answer is one line in it. Is the answer still right?
2. Why does the reranker get *faster* with parent-document retrieval? Explain in two sentences.
3. Look at five chunks of `recursive-500-contextual`. Is the heading always right? (Hint: what happens when a recursive chunk starts at the end of one section?)

### Level 2

1. **Child size.** Try children of 100, 200 and 400 characters. Plot hit@1 and context size. Is there a sweet spot?
2. **Smaller parents.** Use `sections-capped-1000` as the parent chunker instead of `sections`. What happens to hit rate and context size?
3. **Sentence window.** Instead of whole sections, return the matched child plus the two children before and after it. Compare with full parents on hit@3 and context size.

### Level 3

1. **LLM contexts, measured.** Index `recursive-500-llm-context` with your LLM and add it to the scorecard. Does it beat the free prefix? How long did indexing take, and how many tokens did it use?
2. **Contexts for messy documents.** Make a version of the IT help page without any headings, and compare the free prefix with the LLM context on it.
3. **Token budget.** Instead of a fixed k = 3, add parents in order until a budget of 2,000 characters is used up. Compare hit@3 and average context with fixed k.

Share your solutions in [`community-solutions/day-13/<your-username>/`](../community-solutions/README.md).

## Recap

- **Parent-document retrieval**: index small children (precise matching), return their parent sections (complete context). Several children can point at one parent, so fetch extra and de-duplicate.
- **Contextual retrieval**: put "where this chunk comes from" in front of every chunk before indexing. The free version uses the title and heading; the LLM version costs one call per chunk.
- On 61 questions, **parents with contextual children + reranker reached 97% hit@1**, the best so far, and reranking got faster because it scores short children.
- The price is about **3× more context** per answer. Always measure what reaches the LLM, not just the hit rate.
- **Measure your "obvious fixes"**: removing heading-only children looked right and made things worse.

🎉 **Great job!** That's the last new retrieval technique of Week 2. Tomorrow, the review day: one scorecard comparing every strategy from Days 8 to 13, and a look at what each one costs.

---

<div align="center">

[← Day 12](../12_Day_Query_Rewriting/README.md) · [🏠 Home](../README.md) · [Day 14 →](../14_Day_Review_Retrieval_Strategies/README.md)

⭐ If this helped, star the repo so others can find it.

</div>
