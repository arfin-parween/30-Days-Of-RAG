<div align="center">

# 30 Days of RAG: Day 17 · Evaluating RAG (Metrics and LLM-as-Judge)

[← Day 16](../16_Day_Citations_and_Source_Attribution/README.md) · [🏠 Home](../README.md) · [Day 18 →](../18_Day_Conversational_RAG/README.md)

</div>

---

## 📔 Day 17

- [What you'll learn today](#what-youll-learn-today)
- [What to measure: the RAG triad](#what-to-measure-the-rag-triad)
- [How to test a metric](#how-to-test-a-metric)
- [Metrics without an LLM](#metrics-without-an-llm)
- [LLM-as-judge](#llm-as-judge)
- [Judge the judge](#judge-the-judge)
- [Evaluating Ask My Docs end to end](#evaluating-ask-my-docs-end-to-end)
- [Ask My Docs v1.9](#ask-my-docs-v19)
- [Hands-on](#hands-on)
- [Exercises](#-exercises-day-17)
- [Recap](#recap)

## What you'll learn today

Since Day 6 you've measured **retrieval** precisely: hit@k, MRR, a number for every change. Answers got a much rougher check: does the reply contain "27"? Days 15 and 16 kept running into cases that check gets wrong. Today you fix that.

1. **What to measure** in a RAG system: the RAG triad, plus correctness
2. **How to test a metric**: compare it with human labels, using accuracy and Cohen's kappa
3. Measure every metric from Days 7–16 against **36 human-labelled answers**
4. Build an **LLM judge** for correctness and faithfulness, and test it the same way
5. Evaluate Ask My Docs **end to end**, and build **Ask My Docs v1.9**

⏱️ Time: about 2 hours. No new packages.

## What to measure: the RAG triad

A RAG answer can go wrong in three places, and each needs its own measurement:

| | Question | Compares | Needs a reference? | Measured since |
|-|----------|----------|--------------------|----------------|
| **Context relevance** | Did retrieval find the right text? | question ↔ context | Labels help (hit@k), or a judge | Day 6 |
| **Faithfulness** (groundedness) | Is every claim in the answer stated in the context? | context ↔ answer | No | Day 15, roughly |
| **Answer relevance** | Does the answer address the question? | question ↔ answer | No | not yet |
| **Correctness** | Is the answer right? | answer ↔ reference answer | Yes | Day 7, roughly |

The first three are often called the **RAG triad** (the TruLens project popularised the name). Together they tell you *where* a bad answer went wrong:

- **Context wrong** → fix retrieval (Week 2).
- **Context right, answer unfaithful** → the model invented or misread something: fix the prompt or the model.
- **Faithful but irrelevant** → it answered a different question ("Laptops are replaced every 3.5 years" for "my laptop was stolen").

**Reference-free** metrics (faithfulness, answer relevance) need no answer key, so you can run them on live traffic. **Reference-based** metrics (correctness) need someone to write the right answers first, but they're the only way to catch an answer that's faithful to the *wrong* context.

## How to test a metric

A metric is a tool that *claims* to measure something. Before trusting it, check it against people. [`data/eval/judged_answers.jsonl`](../data/eval/judged_answers.jsonl) has **36 answers** to our eval questions, written to look like real model output, each with a reference answer and two human labels:

```json
{"question": "How many vacation days do I get per year?",
 "answer": "Not 27 days as many people think: it's 25 days of paid leave per year.",
 "reference": "27 days of paid annual leave per year, plus public holidays.",
 "correct": false, "faithful": false, "why": "wrong, but contains the right number"}
```

The set deliberately includes the cases that fool simple checks: right answers in other words ("twenty-seven days", "within a quarter of an hour"), wrong answers that contain the right words, refusals phrased differently, true facts that don't answer the question, and the near misses and false premises from Day 15.

For each metric, compare its yes/no verdicts with the labels:

- **Accuracy**: how often the metric and the person agree.
- **Cohen's kappa**: agreement corrected for chance. If 60% of answers are correct, a metric that always says "correct" gets 60% accuracy but a kappa of 0. Above 0.6 is usually called good agreement; 0.4 to 0.6 moderate.
- **False passes**: the metric says yes, the person says no. These are the dangerous ones: bad answers that look good on your dashboard.
- **False fails**: the metric says no to a good answer. Annoying, but you'll notice them.

`metrics.agreement()` computes all four.

## Metrics without an LLM

[`1_metrics_without_an_llm.py`](code/1_metrics_without_an_llm.py) scores the 36 answers with every metric we have that needs no LLM. The thresholds were set before looking at the results:

- **Phrase match**: the Day 7/15 grader. Does the answer contain an accepted phrase?
- **Token F1 ≥ 0.5**: word overlap with the reference answer (the classic SQuAD metric).
- **Embedding similarity ≥ 0.85**: cosine between the answer and the reference.
- **Number check**: Day 15. Every number in the answer must be in the context.
- **Attribution score ≥ −5**: Day 16. Every sentence must have a well-matching source sentence.

```
Correct: does the answer say what the reference says?  (20 yes, 16 no, labelled by a person)

metric                                     accuracy   kappa false pass false fail
phrase match (Days 7, 15)                       69%    0.39          4          7
token F1 >= 0.5                                 69%    0.39          4          7
embedding similarity >= 0.85                    75%    0.51          2          7

Faithful: is every claim in the answer stated in the documents?  (21 yes, 15 no, labelled by a person)

metric                                     accuracy   kappa false pass false fail
number check (Day 15)                           67%    0.23         12          0
attribution score >= -5 (Day 16)                50%   -0.16         15          3
number check + attribution                      58%    0.06         12          3
```

<p align="center">
  <img src="images/metric_agreement.png" alt="Bar chart of Cohen's kappa with human labels. Judging correctness: phrase match 0.39, token F1 0.39, embedding similarity 0.51. Judging faithfulness: number check 0.23, attribution score -0.16, both combined 0.06." width="800">
</p>

What fools them:

```
Answers phrase match passed, that a person marked wrong:
   "Not 27 days as many people think: it's 25 days of paid leave per year."
   "Yes, cats are allowed on Tuesdays; dogs are not allowed."
   "You get 180 euros for every night you are paged."
   "Within 15 minutes, but only during working hours."
```

- **Phrase match** can't read. It finds "27" in an answer that says 25, and "not allowed" in an answer that says cats *are* allowed. It also fails 7 right answers written differently: "twenty-seven", "a day" for "24 hours", "3 o'clock" for "15:00".
- **Token F1 and embedding similarity** measure "sounds like the reference". A wrong number changes one word: "You get 30 days of paid annual leave" lands right at the 0.85 threshold, and its two false passes, "Up to 165 euros per night" for London (0.90) and claiming the 1,000 euro allowance (0.88), are fluent, on-topic and wrong. Similarity did best here, and it still agrees only moderately.
- **The number check never failed a faithful answer** (0 false fails), so when it fires, trust it. But it missed 12 of the 15 unfaithful answers, because most invented facts aren't numbers: a CEO's name, a team, a rule.
- **Attribution is worse than chance at faithfulness** (kappa −0.16). Day 16 already showed why: "The CEO is Maria Duarte" and "the Berlin printer is on the 3rd floor" both find a well-matching sentence. Finding the topic isn't checking the claim.

None of these understands the answer. For that, you need a model that reads.

## LLM-as-judge

An LLM judge is a second LLM call that grades an answer, with a prompt written for grading. [`judge.py`](code/ask_my_docs/judge.py) has two:

**Correctness** compares the answer with the reference:

```
You are a strict evaluator of answers from a question-answering assistant.
You compare an ANSWER with a REFERENCE answer written by an expert who read the documents.

The ANSWER is correct if it gives the same facts as the REFERENCE, in any wording. Numbers written
as words or in another format count as the same: "27" = "twenty-seven", "15:00" = "3 pm".

The ANSWER is incorrect if it:
- contradicts the reference, or gives a different number, person, place or rule
- adds a claim that changes the answer, even if the rest is right
- doesn't answer the question that was asked
- refuses, when the reference gives an answer
- answers, when the reference says the documents don't answer it
- misses that part of the question isn't covered, when the reference says so
...
Reply with JSON only, no other text:
{"reason": "<one sentence>", "correct": true or false}
```

**Faithfulness** splits the answer into claims and checks each one against the context, with no reference needed:

```
{"claims": [{"claim": "Cats are allowed on Tuesdays", "supported": false},
            {"claim": "Dogs are not allowed", "supported": false}]}
```

The design choices matter as much as the wording:

- **Reason first, verdict last.** Models write left to right. A verdict written first is a guess that the reason then justifies; a verdict written last follows from the reasoning.
- **Spell out what "incorrect" means.** "Is this answer correct?" leaves the judge to invent its own standard. The list above encodes every case from Days 15–16: false premises, partial answers, refusals.
- **Per-claim verdicts, aggregated in code.** The faithfulness judge only says yes or no per claim, and Python decides the answer is unfaithful if any claim fails. Models are bad at adding up their own lists.
- **JSON, parsed defensively.** Models wrap JSON in prose or code fences, so `_json()` finds the first `{...}`. A reply it can't read gives `None`, never a silent "yes".
- **Temperature 0**, so the same answer gets the same verdict.

Known weaknesses to watch for:

- **Leniency.** Judges like to say yes, especially to fluent, confident answers.
- **Verbosity bias.** Longer answers get better grades.
- **Self-preference.** A model grades its own style more kindly, so judge with a different model where you can.
- **Weak judges.** A judge smaller than the model it grades misses errors the bigger model makes. Use the strongest model you can afford for evaluation; it runs on hundreds of answers, not millions.

## Judge the judge

The judge is a model, so test it exactly like the other metrics. [`2_llm_judge.py`](code/2_llm_judge.py) runs both judges on the same 36 labelled answers and prints the same table, with the best non-LLM metric next to it:

```
Correct  (20 yes, 16 no, labelled by a person)

metric                                     accuracy   kappa false pass false fail
embedding similarity >= 0.85                    75%    0.51          2          7
LLM judge (your model)                          ...     ...        ...        ...
```

We don't print a judge's numbers here, because they depend completely on the model you use. What to look for:

- **Is kappa above the 0.51 of embedding similarity?** If not, your judge isn't worth its cost yet.
- **Count the false passes.** A judge that passes "Not 27 days… it's 25" is lenient. Tighten the prompt, or use a stronger model.
- **Read every disagreement** with `--show`. Sometimes the judge is wrong. Sometimes *the label* is wrong, or the reference was ambiguous: fix those too. Human labels aren't perfect either; two people labelling the same answers often agree with a kappa of about 0.7–0.9 on clear-cut labels like these, and that's the ceiling to aim for.
- **Unreadable replies** are counted as "no" and reported. Many of them mean the model can't follow the JSON format reliably.

Once your judge agrees well with people on these 36, you can use it on thousands of answers nobody has labelled. That's the point: **label a small set by hand, prove the judge on it, then let the judge scale.**

> 💡 Libraries like **RAGAS**, **DeepEval**, **TruLens** and **Arize Phoenix** ship ready-made versions of these metrics (faithfulness, answer relevancy, context precision and recall) with their own judge prompts. Now you know what's inside them, and that you still have to check their agreement with your own labels.

## Evaluating Ask My Docs end to end

[`3_evaluate_ask_my_docs.py`](code/3_evaluate_ask_my_docs.py) runs Ask My Docs v1.9 on 62 questions (33 answerable, 8 off-topic, 21 hard) and reports everything in one table: retrieval, answers, faithfulness, checks and cost.

```
Ask My Docs v1.9 · prompt v3 · <your model> · 62 questions · with LLM judge

                   n   hit@3  right (phrase)  right (judge)  faithful
answerable        33     97%             ...            ...       ...
off-topic          8       -             ...            ...       ...
near miss         10       -             ...            ...       ...
false premise      6       -             ...            ...       ...
partly             5       -             ...            ...       ...
all               62     97%             ...            ...       ...

checks: quotes found ... · no unsupported numbers ... · citations ok ...
cost:   median ... s per answer · ... prompt tokens on average
phrase match and judge disagree on ... of 62 answers: read those first
```

The hit@3 column is real: 97% on the 33 Week 1 questions. The rest depends on your model. Two habits:

- **Read the disagreements first.** Where the phrase match and the judge disagree, one of them is wrong, and those answers teach you the most about both.
- **Save every run** (it's in `.cache/scorecards/`) and compare runs, not single numbers. Day 21 turns this into the Ask My Docs v2 scorecard.

## Ask My Docs v1.9

[`4_ask_my_docs.py`](code/4_ask_my_docs.py) adds `--judge` (or `:judge` while chatting): after every answer, the faithfulness judge checks each claim against the sources.

```
❓ How many vacation days do I get per year?
   sources (hybrid + rerank → parents):
  [1] 0.716 ██████████████       via child #1  R  -1.13 (was #1)  V #1  B #2 zentrova_handbook.md › Leave and Holidays
  ...

💬 You get 27 days of paid annual leave per year, plus public holidays [1].

   ✅ 1 quote found in the sources
   ✅ citations check out
   📎 sources cited:
      [1] zentrova_handbook.md › Leave and Holidays
   🧑‍⚖️ ✅ judge: faithful · 2/2 claims supported
```

*(The source line is real output. The answer and the judge's verdict are examples; your model's will differ.)*

It costs one more LLM call per answer, so it's off by default. In production, you'd judge a sample of answers in the background instead of every answer while the user waits. That's Day 27, observability.

## Hands-on

From the repo root:

1. **Metrics vs people:** `python 17_Day_Evaluating_RAG/code/1_metrics_without_an_llm.py`
2. **Judge the judge** (needs an LLM, 72 calls): `python 17_Day_Evaluating_RAG/code/2_llm_judge.py --show`
3. **End to end** (needs an LLM): `python 17_Day_Evaluating_RAG/code/3_evaluate_ask_my_docs.py --judge`
4. **Chat:** `python 17_Day_Evaluating_RAG/code/4_ask_my_docs.py --judge`. Try a near miss from Day 15 and watch the judge's verdict.

## 💻 Exercises: Day 17

### Level 1

1. Label five answers yourself, without looking at the labels in `judged_answers.jsonl`. Do you agree with them? If not, who's right?
2. A metric has 90% accuracy and a kappa of 0.1. How is that possible? (Hint: think about what happens if 90% of the answers are correct.)
3. Why does the number check never fail a faithful answer, but miss most unfaithful ones?

### Level 2

1. **Threshold hunting.** Change `SIMILARITY_MIN` from 0.70 to 0.95 in steps of 0.05. Which threshold gives the best kappa? Why is choosing it on the same 36 answers you report on cheating?
2. **Answer relevance.** Write a third judge: does the answer address the question (ignoring whether it's true)? Test it on the "laptops are replaced every 3.5 years" answer and on the refusals.
3. **Judge consistency.** Run `2_llm_judge.py` three times with temperature 0.7 instead of 0. On how many answers does the verdict change? What does that tell you about a single run?

### Level 3

1. **Grow the labelled set.** Run `3_evaluate_ask_my_docs.py`, label 30 of your model's real answers by hand, and add them to `judged_answers.jsonl`. Does the judge agree as well on real answers as on the hand-written ones?
2. **Two judges.** Judge with two different models and count an answer as correct only if both agree. Does kappa improve? What does it cost?
3. **A context-relevance judge.** Without using the evidence labels, ask a judge whether each retrieved section is relevant to the question. Compare its verdicts with the `is_hit()` labels from Day 6.

Share your solutions in [`community-solutions/day-17/<your-username>/`](../community-solutions/README.md).

## Recap

- Measure a RAG system in three places, the **RAG triad** (context relevance, faithfulness, answer relevance), plus **correctness** against a reference.
- **Test every metric against human labels**, with accuracy, Cohen's kappa and false passes. On 36 labelled answers, the best metric without an LLM (embedding similarity) reached a kappa of only 0.51, and phrase match passed answers that say the opposite of the truth.
- **The number check is precise but blind**: it never failed a faithful answer, and missed 12 of 15 unfaithful ones.
- An **LLM judge** reads the answer: reason first, strict definitions, per-claim verdicts added up in code, JSON parsed defensively.
- **Judge the judge** on the labelled set before trusting it, then let it scale to answers nobody has labelled.
- **Ask My Docs v1.9** can judge every answer's faithfulness live.

🎉 **Great job!** You can now measure the answers as carefully as the retrieval. Tomorrow: **conversational RAG**, when the user's question is "and what about Berlin?" and the context is the conversation itself.

---

<div align="center">

[← Day 16](../16_Day_Citations_and_Source_Attribution/README.md) · [🏠 Home](../README.md) · [Day 18 →](../18_Day_Conversational_RAG/README.md)

⭐ If this helped, star the repo so others can find it.

</div>
