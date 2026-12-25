<div align="center">

# 30 Days of RAG: Day 21 · Review: Ask My Docs v2 with a Scorecard

[← Day 20](../20_Day_Multimodal_RAG/README.md) · [🏠 Home](../README.md) · [Day 22 →](../22_Day_RAG_with_LangChain_and_LlamaIndex/README.md)

</div>

---

## 📔 Day 21

- [Week 3 in one picture](#week-3-in-one-picture)
- [Twelve eval files, one scorecard](#twelve-eval-files-one-scorecard)
- [The scorecard](#the-scorecard)
- [What each technique is for](#what-each-technique-is-for)
- [What still fails](#what-still-fails)
- [A regression gate](#a-regression-gate)
- [Ask My Docs v2.0](#ask-my-docs-v20)
- [What the scorecard can't see](#what-the-scorecard-cant-see)
- [Lessons from Week 3](#lessons-from-week-3)
- [Week 3 project](#-week-3-project)
- [Recap](#recap)

## Week 3 in one picture

Week 2 made retrieval good. Week 3 was about everything around it: saying "I don't know", citations, judging answers, conversations, tables, JSON and images. Every day came with its own eval set and its own script. Today you'll put them all in **one scorecard**, run it against Ask My Docs from the end of Week 2 and against **Ask My Docs v2.0**, and turn it into a **regression gate**: one command that tells you whether a change made anything worse.

<p align="center">
  <img src="images/week3_scorecard.png" alt="Dumbbell chart comparing Week 2 (v1.6) with v2.0 on the scorecard, without an LLM. Week 1-2 questions, right section first: 97% in both. Conversation follow-ups, right section first: 68% to 95%. Table lookups, answer in the top chunk: 75% to 88%. Whole-table questions, complete table first: 67% in both. Image questions, right section first: 44% to 88%. Image questions, answer in the context: 6% to 100%." width="800">
</p>

⏱️ Time: about 1 hour, plus the Week 3 project. No new packages, and no LLM needed for the scorecard.

## Twelve eval files, one scorecard

On Day 6 you had one eval file and one number. Now `data/eval/` holds twelve files, and each day measured its own feature with its own script, on its own index. That was right for learning each technique, and it hides two things:

- **Features interact.** Day 19 measured tables without the images, Day 20 measured images without the tables. Nobody measured both together.
- **Nobody reruns twelve scripts after a change.** So a change that helps one day's numbers can quietly break another's.

[`scorecard.py`](code/ask_my_docs/scorecard.py), new in the package, runs every check against **one setup** of Ask My Docs, on **one index** of all eight course documents (`data/`, `data/tables/`, `data/images/`):

| Check | Eval set | Counts | Day |
|-------|----------|--------|-----|
| retrieval | `ask_my_docs_eval`, `exact_terms`, `messy_questions` (61) | right section at #1, in the top 3 | 1–14 |
| conversations | `conversations` (8 × 4 messages) | right section at #1, follow-ups and all | 18 |
| tables | `table_questions` (30) | row + column + value in the top chunk; whole table | 19 |
| images | `image_questions` (16) | image's section first; answer in the context | 20 |
| gate | `unanswerable` (8) + the 61 | refused before the LLM, right and wrong | 15 |
| answer checks | `judged_answers` (36, labelled by people) | the number check flags unfaithful answers, and not faithful ones | 15, 17 |
| citations | `claims` (24 supported claims) | computed citation points to the right section | 16 |
| structured | `structured_replies` (20) | wrong JSON accepted; good JSON rejected | 19 |

A `Setup` says which features are on, one field per day:

```python
@dataclass
class Setup:
    name: str
    chunker: str = PARENT_CHUNKER     # with parents=False: any chunker from chunkers.py (Day 6)
    parents: bool = True              # search children, return their sections (Day 13)
    rerank: bool = True               # cross-encoder over the top 20 (Day 11)
    tables: bool = True               # tables as Markdown, one child chunk per row (Day 19)
    describe: str = "handwritten"     # how images become text: alt, handwritten or llm (Day 20)
    memory: str = "heuristic"         # how a follow-up becomes a search query (Day 18)
    gate: float | None = None         # refuse below this reranker score; off, as Day 15 advises
    checks: bool = True               # answer checks and computed citations (Days 15-16)
    structured: str = "grounded"      # plain = json.loads; grounded = find + schema + values (Day 19)

WEEK2 = Setup("week2", tables=False, describe="alt", memory="last", checks=False, structured="plain")
V2 = Setup("v2")
```

Every number is a **count** ("21 of 22"), so one question changing is visible. Each metric also knows which direction is good ("answerable questions refused" should stay at 0) and keeps the list of questions it failed.

## The scorecard

[`1_scorecard.py`](code/1_scorecard.py) runs both setups:

```bash
python 21_Day_Review_Ask_My_Docs_v2/code/1_scorecard.py
```

```
                                                           Week 2           v2
retrieval (Day 1-14)
   everyday questions: hit@1 ↑                         32/33  97%   32/33  97%
   names and codes: hit@1 ↑                            16/16 100%   16/16 100%
   messy questions: hit@1 ↑                            11/12  92%   11/12  92%
   all 61: hit@3 ↑                                     60/61  98%   60/61  98%
conversations (Day 18)
   follow-ups: hit@1 ↑                                 15/22  68%   21/22  95%
   all messages: hit@1 ↑                               25/32  78%   31/32  97%
tables (Day 19)
   lookups: answer in the top chunk ↑                  18/24  75%   21/24  88%
   whole-table questions: complete table ↑               4/6  67%     4/6  67%
images (Day 20)
   image's section first ↑                              7/16  44%   14/16  88%
   answer in the context ↑                              1/16   6%   16/16 100%
gate (Day 15)
   off-topic questions refused ↑                         0/8   0%     0/8   0%
   answerable questions refused ↓                       0/61   0%    0/61   0%
answer checks (Day 15)
   unfaithful answers flagged ↑                                 -    3/15  20%
   faithful answers flagged ↓                                   -    0/21   0%
citations (Day 16)
   claims cited to the right section ↑                          -   24/24 100%
structured (Day 19)
   wrong replies accepted ↓                             7/20  35%    0/20   0%
   good replies rejected (retry) ↓                      5/20  25%    3/20  15%

↑ higher is better, ↓ lower is better · - = the feature doesn't exist in that version
Week 2  8 documents · retrieval 321 ms (median) · context 2,688 characters (mean) · whole run 49 s
v2      8 documents · retrieval 303 ms (median) · context 2,760 characters (mean) · whole run 68 s
```

*(For Week 2, "structured" reads the replies with plain `json.loads`, the way most first attempts do. Week 2 had no JSON output at all.)*

Read it group by group:

- **Retrieval didn't move**, and that's the result you want. v2 indexes three more documents (tables and a guide full of image descriptions), and the 61 questions from Weeks 1–2 still get 97% at #1.
- **Conversations: 68% → 95%** on follow-ups, from the follow-up detector alone (Day 18). It needs no LLM. The app's default, condensing with the LLM, isn't in this table because it needs a model.
- **Tables: 75% → 88%.** That 75% is higher than Day 19's 25%, and the reason is worth knowing: Day 19 measured plain chunks, while the Week 2 retriever already returns **parent sections**, and a section holds the whole table as text. Rows as chunks (Day 19) still add three lookups.
- **Images: 6% → 100%** of answers in the context. This is the biggest jump in the table, and it comes from adding text, not from a better retriever.
- **Structured: 7 wrong replies accepted → 0.** The cost is 3 good replies rejected, which a retry fixes (Day 19).
- **The gate is off in v2**, as Day 15 advised (it refuses "the app where you put receipts in" unless questions are rewritten first). Its rows are there so that turning it on is *measured*, not guessed. That's below.

And one result no single day could show: **whole-table questions are at 4/6, but Day 19 measured 5/6.** The difference is the images. With the visual guide in the index, "Which office has the most desks?" now retrieves the **Lisbon floor plan's description** first: it's full of desks, seats and rooms. Two features that each passed their own eval collide in a shared index. That's exactly why you run everything together.

## What each technique is for

| Day | Technique | Fixes | Costs | Measured here | Reach for it when |
|-----|-----------|-------|-------|---------------|-------------------|
| 15 | Grounded prompt, evidence quotes | Answers from outside knowledge; no way to say "I don't know" | ~180 prompt tokens per question | needs an LLM (`--llm`) | Always. It's the cheapest fix there is. |
| 15 | Answer checks | Invented numbers and quotes | Nothing: no LLM call | 3 of 15 unfaithful answers flagged, 0 of 21 faithful | Always, but know it misses most errors |
| 15 | Relevance gate | LLM calls for clearly off-topic questions | Refuses badly typed real questions | Off in v2; see the regression gate | High volume, with query rewriting |
| 16 | Citations | Answers nobody can verify | Longer answers; a check per answer | 24/24 claims cited to the right section | Users need to trust or check answers |
| 17 | LLM judge | Metrics that can't read | One or two LLM calls per answer | needs an LLM (`--llm --judge`) | Evaluating answers, on a sample in production |
| 18 | Follow-up handling | "And in Paris?" finding nothing | One small LLM call (condense), or none (heuristic) | Follow-ups 68% → 95% | Any chat interface |
| 19 | Tables as rows | A cell value without its column name | More chunks | Lookups 75% → 88% | Documents with tables: most real ones |
| 19 | Validated JSON | Wrong values that code trusts silently | A retry when a good reply is rejected | Wrong replies accepted 7 → 0 | Code consumes the answer |
| 20 | Image descriptions | Facts that exist only in pixels | A vision-LLM call per image, once | Answer in the context 6% → 100% | Diagrams, charts, screenshots, scans |

The pattern is the same as Week 2: start with what's free (the prompt, the checks, tables as rows), **add the eval set before the feature**, and keep a feature only if the scorecard says it pays for itself.

## What still fails

[`3_what_still_fails.py`](code/3_what_still_fails.py) prints every question v2 gets wrong, from the failures the scorecard saved:

```
retrieval · everyday questions: hit@1  (32/33)
   "Where should I keep API keys and passwords for my service?"  ->  #1 zentrova_it_help.html › Resetting your password  (answer: zentrova_engineering_guide.md, not in the top 3)

retrieval · messy questions: hit@1  (11/12)
   "the app where you put receipts in"  ->  #1 zentrova_it_help.html › Introduction  (answer: zentrova_handbook.md, #3)

conversations · follow-ups: hit@1  (21/22)
   "Where do I book the hotel then?" (follow-up)  ->  searched "How much can I spend on a hotel in London? Where do I book the hotel then?"  ->  #1 zentrova_travel_policy.pdf › Hotels · p. 1-2

tables · lookups: answer in the top chunk  (21/24)
   "Until when is the Lisbon office open?"  ->  #1 zentrova_visual_guide.md › Holiday office closures: "> Image description (holiday_memo_scan.jpg): A scanned paper"
   "How much RAM do engineers get?"  ->  #1 zentrova_engineering_guide.md › On-call: "After every P1 incident and every P2 incident that lasted mo"
   "How long does the Lock the Lab training take?"  ->  #1 zentrova_handbook.md › Security: "Passwords must be at least 16 characters long. Every employe"

tables · whole-table questions: complete table  (4/6)
   "Which office has the most desks?"  ->  #1 zentrova_visual_guide.md › Lisbon office floor plan: "> Image description (lisbon_floor_plan.png): A floor plan ti"
   "What is the cheapest paid course?"  ->  #1 zentrova_training_catalogue.pdf › Booking a course · p. 1: "start date. Lock the Lab is booked automatically when you jo"

images · image's section first  (14/16)
   "Where can dogs stay in the Lisbon office?"  ->  #1 zentrova_handbook.md › Office Pets  (image: lisbon_floor_plan.png)
   "What is the staging environment called?"  ->  #1 zentrova_engineering_guide.md › Development Environment  (image: deploy_pipeline.png)
...
```

Sort each one by **what kind of problem it is**, because each kind has a different fix:

| Kind | Examples | Fix |
|------|----------|-----|
| **Vocabulary gap** | "API keys" (documents say "secrets"), "RAM" (the table says "Memory") | Fix the document, or rewrite the question (Day 12) |
| **Messy question** | "the app where you put receipts in" | Query rewriting (Day 12); it's at #3, so the LLM still gets it |
| **Two documents on one topic** | Dogs: the handbook's Office Pets section vs the floor plan's dog corner; "Lisbon office open" vs the holiday memo | Not always wrong: both are relevant. Check the *answer in the context* metric (16/16) before fixing anything |
| **A feature collision** | "Which office has the most desks?" → the floor plan | A metadata filter, or keep image descriptions out of table questions; measure both |
| **A follow-up the heuristic over-joins** | "Where do I book the hotel then?" kept the London question | `--memory condense` with an LLM (Day 18) |
| **A check that can't read** | 12 of 15 unfaithful answers have no wrong number: "The CEO is Maria Duarte" | The LLM judge (Day 17) |

Not every failure needs fixing. The dog question lands on the handbook's *Office Pets* section, which is a perfectly good source; the answer is still in the context. A scorecard tells you where to look, not what to do.

## A regression gate

A scorecard you run once is a report. One you run after **every change** is a safety net. [`2_regression_gate.py`](code/2_regression_gate.py) does three things:

1. runs the scorecard for v2 **with your change**,
2. compares every number with the baseline in [`data/eval/scorecard_baseline.json`](../data/eval/scorecard_baseline.json) (written by `1_scorecard.py --save-baseline`),
3. lists what got worse, with the questions that flipped, and **exits with code 1**, so CI can block the change (Day 29).

With no change, it passes:

```
✅ nothing worse than the baseline (0 better)
```

**What if we dropped the reranker** to save 250 ms per question?

```bash
python 21_Day_Review_Ask_My_Docs_v2/code/2_regression_gate.py --no-rerank
```

```
Changed:  rerank=False
                                                         baseline          now
retrieval (Day 1-14)
   everyday questions: hit@1 ↑                         32/33  97%   27/33  82%  ▼ worse
   names and codes: hit@1 ↑                            16/16 100%   16/16 100%
   messy questions: hit@1 ↑                            11/12  92%    8/12  67%  ▼ worse
   all 61: hit@3 ↑                                     60/61  98%   59/61  97%  ▼ worse
...
images (Day 20)
   image's section first ↑                             14/16  88%   13/16  81%  ▼ worse
...

▼ retrieval · messy questions: hit@1: newly failing
   "vacation??"  ->  #1 zentrova_engineering_guide.md › On-call  (answer: zentrova_handbook.md, #2)
   "baby on the way, how much time off do I get"  ->  #1 zentrova_engineering_guide.md › On-call  (answer: zentrova_handbook.md, #3)
   "how long till my pw expires"  ->  #1 zentrova_handbook.md › Leave and Holidays  (answer: zentrova_it_help.html, #2)

❌ 4 metrics worse than the baseline (0 better). Exit code 1.
```

Day 11's lesson, now checked automatically: the reranker carries the everyday and messy questions. Tables, conversations and citations didn't move, so the reranker isn't what makes them work.

Going back to Week 1's chunks is worse still: `--chunker recursive-500` (plain 500-character chunks, no parents) makes **8 metrics** worse, and tables suffer most (lookups 21/24 → 15/24, complete tables 4/6 → 1/6), because a table split into 500-character pieces loses either its rows or its column names.

**What about turning the gate on?**

```bash
python 21_Day_Review_Ask_My_Docs_v2/code/2_regression_gate.py --gate -9
```

```
gate (Day 15)
   off-topic questions refused ↑                         0/8   0%     3/8  38%  ▲ better
   answerable questions refused ↓                       0/61   0%    1/61   2%  ▼ worse

▼ gate · answerable questions refused: newly failing
   "the app where you put receipts in"  (reranker score -10.44)

❌ 1 metric worse than the baseline (1 better). Exit code 1.
```

This is a **trade**, and the gate shows both halves: three off-topic questions no longer cost an LLM call, and one real question gets "I don't know". The script can't decide whether that's worth it. You can: accept it, add query rewriting first, or leave the gate off. If you accept a trade, save a new baseline and say why in the commit message.

Three rules make a regression gate useful instead of annoying:

- **Count questions, not percentages.** "32/33 → 27/33" tells you five questions to read; "97% → 82%" doesn't.
- **Show the questions that flipped.** A red number sends you to a list; the list tells you what broke.
- **Keep timings out of pass/fail.** They depend on the machine, so the gate prints them and never fails on them. The same goes for small differences across machines: if your scores wobble by a question, use `--tolerance 1`.

## Ask My Docs v2.0

[`4_ask_my_docs.py`](code/4_ask_my_docs.py) is the Day 20 app with Week 3 switched on by default:

- With the course documents, it loads **all eight**: the four from Week 1, the three table documents and the visual guide. That's the index the scorecard measures. `--no-tables` and `--no-images` leave them out.
- `:score` runs the scorecard's retrieval checks on the index **you're chatting with**, next to the baseline. Change something with `:rerank off` or `:search bm25`, and see what it costs:

```
❓ :rerank off
   now searching with hybrid → parents

❓ :score
                                                            now     baseline   (hybrid → parents)
   retrieval · everyday questions: hit@1            27/33  82%   32/33  97%  ▼
   retrieval · names and codes: hit@1               16/16 100%   16/16 100%
   retrieval · messy questions: hit@1                8/12  67%   11/12  92%  ▼
   retrieval · all 61: hit@3                        59/61  97%   60/61  98%  ▼
   conversations · follow-ups: hit@1                21/22  95%   21/22  95%
   conversations · all messages: hit@1              31/32  97%   31/32  97%
   tables · lookups: answer in the top chunk        21/24  88%   21/24  88%
   tables · whole-table questions: complete table     4/6  67%     4/6  67%
   images · image's section first                   13/16  81%   14/16  88%  ▼
   images · answer in the context                   16/16 100%   16/16 100%
```

Here's everything Ask My Docs does now, in the order a question meets it:

```
question ──► follow-up? condense it into a standalone question             Day 18
         ──► filters from the question ("in Berlin", "IT documents")       Day 9
         ──► hybrid search: vectors + BM25 over contextual children        Days 8, 10, 13
             (table rows are children too; images were described at indexing)  Days 19, 20
         ──► rerank the top 20 ──► (optional) refuse if the best is off-topic  Days 11, 15
         ──► parent sections, numbered [1] [2] [3]                         Days 13, 16
         ──► grounded prompt v3: evidence first, cite every sentence       Days 15, 16
             (+ images for a vision model, or a JSON schema)               Days 19, 20
         ──► check quotes, numbers, citations; optional faithfulness judge Days 15-17
```

All of it is in one package of 27 small modules, and every module still names the day that introduced it.

## What the scorecard can't see

Everything in today's table runs without an LLM, so it's fast, free and the same on every run. That's also its limit:

- **It doesn't grade answers.** Retrieval being right doesn't make the answer right. `1_scorecard.py --llm` adds four rows from 62 real answers: right answers (phrase match), unanswerable questions refused or corrected, quotes and numbers checked, citations checked. Add `--judge` for the LLM judge's verdicts. We don't print those numbers here, because they depend on your model. Run them, and save the baseline *with* them if your model is fixed.
- **The eval sets are small.** 16 image questions means one question is 6 points. Treat a change of one question as a reason to read that question, not as a trend.
- **The course was built while looking at these questions.** Every chunker, prompt and threshold was chosen on them. Your numbers on *your* documents will be lower, and those are the ones that count. That's the Week 3 project.
- **The hand-labelled sets test the checks, not the model.** "3 of 15 unfaithful answers flagged" is about the number check, on answers people wrote. Real model errors may be easier or harder to catch.

## Lessons from Week 3

1. **Teach the model to refuse, then check that it does.** A grounded prompt with an exact refusal string makes "I don't know" both possible and testable (Day 15).
2. **Make answers checkable.** Evidence quotes, numbered citations and JSON schemas exist so code can verify them, for free, on every answer (Days 15, 16, 19).
3. **Test your metrics before trusting them.** Phrase match agreed with people only weakly (kappa 0.39), and attribution was worse than chance at faithfulness. Label 30 answers by hand, then measure the metric against them (Day 17).
4. **The most important input is often not the question.** Follow-ups need the conversation (Day 18); tables need their column names (Day 19); images need text (Day 20).
5. **Upper bounds first.** Hand-written standalone questions and image descriptions showed how good it *could* get, before spending LLM calls on making them (Days 18, 20).
6. **Measure everything together.** The table/image collision appeared only when both were in one index.
7. **Make "did it get worse?" a command**, not a feeling. Then run it on every change.

## 🏗️ Week 3 project

Give **your own documents** (from the Week 1 and 2 projects) a scorecard:

1. **Three new eval files** in the JSONL format of `data/eval/`: 10 questions your documents can't answer (some off-topic, some near misses), 2 conversations of 4 messages with follow-ups, and 10 questions about a table or an image in your documents.
2. **Your scorecard.** Copy `scorecard.py`, point `load_documents()` at your files and the checks at your eval files, and run Week 2 against v2. Which Week 3 feature helps most on *your* data? Do any two features collide?
3. **A baseline and a gate.** Save the baseline, then try three changes with `2_regression_gate.py` (a different chunker, no reranker, the gate). Write down which trade you'd accept and why.
4. **Answers.** If you have an LLM, run `--llm --judge` and read 10 answers the judge marked wrong. Is the judge right?
5. **Write it up** in a short README: your scorecard table, your failure triage (which kinds of problems), and one change the gate stopped you from shipping.

Share it in [`community-solutions/day-21/<your-username>/`](../community-solutions/README.md).

## Recap

- **One scorecard, 17 metrics, 8 checks, no LLM**: every eval set from Weeks 1–3, against one setup, on one index of all the course documents, in about a minute per setup.
- **What Week 3 bought**, at the same retrieval quality (97%): follow-ups **68% → 95%**, table lookups **75% → 88%**, image answers in the context **6% → 100%**, wrong JSON accepted **7 → 0**.
- Running everything together found what no single day could: the **floor plan's description steals a table question**.
- **What still fails** falls into kinds: vocabulary gaps, messy questions, two good sources, feature collisions and checks that can't read. Each kind has its own fix, and some need none.
- The **regression gate** compares every count with a saved baseline, shows the questions that flipped and exits 1 on any regression. It caught both the reranker's value and the gate's trade.
- **Ask My Docs v2.0** loads everything by default and has `:score` built in.

🎉 **Three weeks done!** You've built a RAG system from scratch and you can measure every part of it. **Week 4 is about the real world**: frameworks (and what they hide), knowledge graphs, agents, MCP, caching and cost, observability, security and deployment. Your scorecard comes along: it's how you'll know whether each of those helps.

---

<div align="center">

[← Day 20](../20_Day_Multimodal_RAG/README.md) · [🏠 Home](../README.md) · [Day 22 →](../22_Day_RAG_with_LangChain_and_LlamaIndex/README.md)

⭐ If this helped, star the repo so others can find it.

</div>
