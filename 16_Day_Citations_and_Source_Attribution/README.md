<div align="center">

# 30 Days of RAG: Day 16 · Citations and Source Attribution

[← Day 15](../15_Day_Grounded_Prompts_and_I_Dont_Know/README.md) · [🏠 Home](../README.md) · [Day 17 →](../17_Day_Evaluating_RAG/README.md)

</div>

---

## 📔 Day 16

- [What you'll learn today](#what-youll-learn-today)
- [Why citations matter](#why-citations-matter)
- [Four ways to attribute an answer](#four-ways-to-attribute-an-answer)
- [Numbered sources](#numbered-sources)
- [Asking for citations: prompt v3](#asking-for-citations-prompt-v3)
- [Checking citations](#checking-citations)
- [Computing citations](#computing-citations)
- [What attribution can't tell you](#what-attribution-cant-tell-you)
- [Ask My Docs v1.8](#ask-my-docs-v18)
- [Hands-on](#hands-on)
- [Exercises](#-exercises-day-16)
- [Recap](#recap)

## What you'll learn today

Yesterday Ask My Docs learned to quote its evidence. Today every sentence of an answer points to **the source it came from**: a file, a section, and for PDFs a page.

1. Why citations matter, and four ways to produce them
2. **Numbered sources** in the context, and **prompt v3**, which cites after every sentence
3. **Checking citations** in code: they must exist, cover every sentence, and point to the right source
4. **Computing citations** without the LLM, measured on a new set of 32 claims
5. What attribution **can't** tell you
6. Build **Ask My Docs v1.8**

⏱️ Time: about 1.5 hours. No new packages.

## Why citations matter

An answer without sources asks the user to trust it. An answer with sources lets them **check** it:

- **Trust.** Users can click through to the policy instead of taking the assistant's word for it. In HR, legal, finance or medicine, that's often a requirement, not a nice-to-have.
- **Verification.** A citation turns "is this answer right?" into "does this sentence match this source?". That question is much easier, for people and for code.
- **Debugging.** When an answer is wrong, the citation tells you whether retrieval failed (the right source wasn't there) or generation failed (it was there, and the model misread it).
- **Freshness.** A citation to `travel_policy_2024.md` is an instant warning that something old slipped through (remember Day 9).

## Four ways to attribute an answer

| Style | What the user sees | How it's made | Checkable? |
|-------|--------------------|---------------|-----------|
| **Source list** | "Sources: Hotels, VPN" under the answer | List every retrieved chunk (Ask My Docs until today) | No: it lists what was *retrieved*, not what was *used* |
| **Inline citations** | "…190 euros per night [1]." | The LLM writes them (prompt v3) | Partly: numbers must exist and quotes must match |
| **Quote-level** | The exact source sentence behind each claim | The LLM quotes evidence (Day 15) | Yes: a quote is in the source or it isn't |
| **Computed** | "…190 euros per night [1]." | Code matches each sentence to a source sentence | It *is* a check: works for any model's answer |

Ask My Docs v1.8 uses the last three together: the LLM cites and quotes, code checks both, and attribution is computed as a second opinion.

## Numbered sources

Since Day 5 every chunk has carried a label (`file › section · page`). For citations, the context also gives each source a short number the model can write after a sentence. [`1_numbered_sources.py`](code/1_numbered_sources.py) shows what the LLM sees:

```
Q: Do I need the VPN at a hotel, and what is the hotel limit in Berlin?

   [1] zentrova_travel_policy.pdf › Hotels · p. 1-2
   ## Hotels
   Hotel costs are reimbursed up to 165 euros per night. In Berlin, London and Lisbon
   …

   [2] zentrova_it_help.html › Connecting to the VPN
   ## Connecting to the VPN
   Use the VPN client called Tunnelo whenever you work on public Wi-Fi, such as in cafes, hotels or airports. …

   [3] zentrova_travel_policy.pdf › Booking Travel · p. 1
   …

What citations cost, in tokens (cl100k_base):
   context with labels only (v0-v2)     233
   context with numbered labels (v3)    242
   system prompt v2                     280
   system prompt v3                     337
```

Why short numbers and not the labels themselves? A model copying `zentrova_travel_policy.pdf › Hotels · p. 1-2` after every sentence wastes tokens and makes typos. `[1]` is short, hard to get wrong, and your code maps it back to the full label. Numbering costs 9 tokens here, and the extra citation rules 57.

## Asking for citations: prompt v3

[`prompt.py`](code/ask_my_docs/prompt.py) adds **v3**: v2 from Day 15, plus numbered sources. The rules that change:

```
2. First find the sentences in the sources that answer the question. Copy them word for word,
   each in double quotes after its source number, on a line that starts with "Evidence:".
3. Then answer on a line that starts with "Answer:", in one to three sentences, using only that evidence.
   End every sentence with the number of the source it comes from, like [2], or [1][3] for two sources.
5. If the evidence answers only part of the question, answer that part, then say what is missing,
   starting with "The documents don't say". That sentence needs no source number.

Example of the format:
Evidence: [2] "Laptops are replaced every 3.5 years."
Answer: Laptops are replaced every 3.5 years [2].
```

The evidence quotes now carry source numbers too. That's what makes the third check below possible.

## Checking citations

<p align="center">
  <img src="images/cited_answer.svg" alt="Diagram. Three numbered sources on the left: [1] travel policy, Hotels, pages 1-2; [2] IT help, Connecting to the VPN; [3] travel policy, Booking Travel, retrieved but not cited. On the right, a prompt v3 reply: an Evidence line with quotes marked [2] and [1], and an Answer whose two sentences end in [2] and [1], with arrows to the sources. Below, three checks: every [n] exists, every sentence has a citation, each quote is in the source it names." width="900">
</p>

[`citations.check_citations()`](code/ask_my_docs/citations.py) runs three checks, with no LLM:

1. **It exists.** Every `[n]` is between 1 and the number of sources. Models do write `[4]` when there are three sources.
2. **It's there.** Every sentence has a citation, except refusals and "The documents don't say…".
3. **It's right.** Each evidence quote is in the source it's attributed to. If it's somewhere else, the check says where.

[`3_check_citations.py`](code/3_check_citations.py) runs them on **example replies, written by hand** to show the mistakes models make. The sources are real, retrieved by Ask My Docs for each question:

```
A QUOTE CITED TO THE WRONG SOURCE
Q: How much is the daily allowance abroad, and are meals included?
   [1] zentrova_travel_policy.pdf › Daily Allowance · p. 2
   [2] zentrova_handbook.md › Expenses
   [3] zentrova_handbook.md › Remote Work
   Evidence: [1] "When travelling abroad, employees receive a daily allowance of 42 euros" [1] "Meals during business travel are covered up to 55 euros per day."
   Answer: The daily allowance abroad is 42 euros [1]. Meals are not included; they are covered separately, up to 55 euros per day [1].
   ⚠️  quote cited as [1], but it's in [2]: "Meals during business travel are covered…"

A SOURCE THAT DOESN'T EXIST
Q: How many vacation days do I get per year?
   ...
   Answer: You get 27 days of paid annual leave [1]. Up to 6 unused days can be carried over [4].
   ⚠️  [4] doesn't exist

A SENTENCE WITHOUT A CITATION
Q: What happens if I lose my laptop?
   ...
   Answer: Report it to the IT desk within 24 hours [1]. Send an email to itdesk@zentrova.example.
   ⚠️  no citation: "Send an email to itdesk@zentrova.example."
```

The wrong-source case matters most. The facts are all true, so Day 15's checks pass: the quote *is* in the context. But a user who clicks `[1]` to verify the meals rule lands on the Daily Allowance section and doesn't find it. A wrong citation is worse than none, because it makes checking harder.

## Computing citations

Asking the LLM is one way. The other: **compute** which source supports each sentence, with the tools from Week 2. This works for any answer from any model, including one that ignored the citation format.

To measure how well that works, [`data/eval/claims.jsonl`](../data/eval/claims.jsonl) has **32 claims**. 24 paraphrase one fact from one section, using different words from the documents. 8 are not supported:

```
{"claim": "Your account is blocked for half an hour after five failed logins.", "source": "zentrova_it_help.html", "section": "Resetting your password", "supported": true}
{"claim": "Each week on call pays 250 euros.", "source": "zentrova_engineering_guide.md", "section": "On-call", "supported": false, "why": "wrong number (180)"}
```

[`2_attribute_claims.py`](code/2_attribute_claims.py) tries four methods against all 28 sections of the current documents:

```
Which section does each claim come from? 24 paraphrased claims, 28 sections, 128 sentences

method                             right section  ms/claim
BM25 over sections                     23/24  96%         0
vectors over sections                  20/24  83%         7
vectors over sentences                 24/24 100%         8
vectors -> reranker (top 20)           24/24 100%       170
```

- **Sentences beat sections.** One sentence carries one fact, so its vector is sharp. A whole section's vector is a blurry average of many facts: the chunk-size lesson from Day 6 and Day 13, again.
- **BM25 does surprisingly well** because claims share key terms with their source (Ledgerly, Tunnelo, Wayfare), even when paraphrased.
- **The reranker didn't beat plain vectors here**, at 20× the cost. On a real answer, though, it only compares against the sentences of three sources (10 for the question below), so a two-sentence answer takes about 150 ms, and its score is useful (below).

`citations.attribute()` uses the reranker over the sentences of the retrieved sources. On the example reply without citations, it finds both:

```
NO CITATIONS AT ALL (A V2 REPLY)
   Answer: Yes, use the Tunnelo VPN on hotel Wi-Fi. The hotel limit in Berlin is 190 euros per night.
   computed citations (reranker):
     "Yes, use the Tunnelo VPN on hotel Wi-Fi."  ->  [2]  (score 7.2: "Use the VPN client called Tunnelo whenever you wor…")
     "The hotel limit in Berlin is 190 euros per night."  ->  [1]  (score 7.4: "In Berlin, London and Lisbon the limit is 190 euro…")
```

## What attribution can't tell you

Finding *where* a claim would come from is not the same as knowing the source *supports* it. The second half of `2_attribute_claims.py` attributes the 8 unsupported claims:

```
supported  score  numbers   claim  ->  best supporting sentence
yes        -3.99  ok        "API keys are fetched from a vault while the service runs, never kept in the repository."
                  ->  "Secrets are never stored in code or in environment files: they are loaded at runtime from the c…"
NO          2.82  ok        "Staff get thirty days of holiday a year."
                  ->  "Full-time employees receive 27 days of paid annual leave plus public holidays."
NO          4.23  MISSING   "Each week on call pays 250 euros."
                  ->  "Engineers receive an on-call bonus of 180 euros for every week they are on call, plus 60 euros …"
NO          1.68  MISSING   "A night in a London hotel is covered up to 220 euros."
                  ->  "In Berlin, London and Lisbon the limit is 190 euros per night."
NO          3.70  ok        "Employees can work from abroad for up to two months a year."
                  ->  "Working from another country is allowed for up to 34 days per calendar year and must be approve…"
NO          1.34  ok        "Cats are welcome in the office on Mondays."
                  ->  "Dogs are welcome in the Lisbon office on Tuesdays and Thursdays."
NO         -0.27  ok        "The Lisbon office has a gym on the ground floor."
                  ->  "In Lisbon it is on the 3rd floor next to the kitchen."
NO         -4.03  ok        "Employees get a free lunch every Friday."
                  ->  "Every second Friday of the month is a "Quiet Friday": no meetings may be scheduled, and Slack n…"
NO         -9.15  MISSING   "The company matches pension contributions up to 5 percent."
                  ->  "The company pays a one-time home office allowance of 640 euros, claimable during your first 90 …"

reranker score of the best sentence: supported claims -3.99 to 9.39, unsupported -9.15 to 4.23
```

- **A wrong number on the right topic attributes perfectly.** "250 euros" finds the on-call sentence with a score of 4.23. The citation would look right, and the sentence is false.
- **Day 15's number check catches some of these**: 250, 220 and the pension's 5. It misses "thirty" and "two months", which are written in words, and the cat contradiction has no number to check.
- **The score can't separate them.** Supported claims range from −3.99 to 9.39 and unsupported ones from −9.15 to 4.23. A very low score is a red flag ("free lunch", "pension"); a high score proves nothing. Ask My Docs v1.8 flags computed citations below −5 as weak support, and never treats a high score as proof.

Deciding whether a source **entails** a sentence (says it, not just talks about it) takes a model that reasons about meaning: a natural-language-inference model or an LLM judge. That's tomorrow.

## Ask My Docs v1.8

[`4_ask_my_docs.py`](code/4_ask_my_docs.py):

- **Prompt v3** by default: numbered sources, a citation after every sentence
- **Numbered sources** in the retrieval list, so you can follow the citations
- **Citation checks** under every answer, then **📎 sources cited**: only the sources the answer used, with file, section and page
- **`--attribute`** (or `:attribute` while chatting) computes each sentence's source with the reranker, and warns when the LLM cited a different one, or when no source sentence supports it well. It works with every prompt, even v0.

```
$ python 16_Day_Citations_and_Source_Attribution/code/4_ask_my_docs.py --attribute
📚 Ask My Docs v1.8 · data · children-200-contextual-of-sections · hybrid + rerank → parents · k=3 · prompt v3 · llama3.2

❓ Do I need the VPN at a hotel, and what is the hotel limit in Berlin?
   sources (hybrid + rerank → parents):
  [1] 0.752 ███████████████      via child #1  R  -0.66 (was #1)  V #1  B #1 zentrova_travel_policy.pdf › Hotels · p. 1-2
  [2] 0.700 ██████████████       via child #2  R  -4.28 (was #2)  V #2  B #3 zentrova_it_help.html › Connecting to the VPN
  [3] 0.641 █████████████        via child #4  R -10.00 (was #4)  V #5  B #7 zentrova_travel_policy.pdf › Booking Travel · p. 1

💬 Yes, use the Tunnelo VPN on hotel Wi-Fi [2]. The hotel limit in Berlin is 190 euros per night [1].

   ✅ 2 quotes found in the sources
   ✅ citations check out
   📎 sources cited:
      [1] zentrova_travel_policy.pdf › Hotels · p. 1-2
      [2] zentrova_it_help.html › Connecting to the VPN
   🔍 computed citations (reranker):
      [2] "Yes, use the Tunnelo VPN on hotel Wi-Fi."  (score 7.2)
      [1] "The hotel limit in Berlin is 190 euros per night."  (score 7.4)
   ⏱ retrieve 592 ms (rerank 568 ms) · generate 1.9 s · 1,180 prompt tokens
```

*(The sources and retrieval time are real output, and so are the computed citations for this answer. The answer, its checks, generate time and prompt tokens are an example; your model's wording will differ.)*

Source [3] was retrieved but not cited, so it isn't in the 📎 list. That's the difference from a plain source list: users see what the answer used, not everything that was looked at.

## Hands-on

From the repo root:

1. **Numbered sources:** `python 16_Day_Citations_and_Source_Attribution/code/1_numbered_sources.py "your question"`
2. **Attribution, measured:** `python 16_Day_Citations_and_Source_Attribution/code/2_attribute_claims.py`
3. **Citation checks:** `python 16_Day_Citations_and_Source_Attribution/code/3_check_citations.py`
4. **Chat:** `python 16_Day_Citations_and_Source_Attribution/code/4_ask_my_docs.py --attribute`. Ask a question that needs two sources (like the one above), then `:prompt v1` and ask again: the citations are computed instead.

## 💻 Exercises: Day 16

### Level 1

1. Write five more paraphrased claims for `claims.jsonl`, trying to fool BM25: use no words from the source sentence. Does BM25 still find the section? Do the vectors?
2. Why is a citation to the wrong source worse than no citation? Give an example from the Zentrova documents.
3. Ask Ask My Docs a question where the answer is spread over two sections. Does your model cite both?

### Level 2

1. **Citations with page links.** Turn each `📎` line into a clickable `file:///…/zentrova_travel_policy.pdf#page=2` link (most PDF viewers support `#page=`). Print it in the terminal and check that it opens the right page.
2. **Fix it instead of flagging it.** When `check_citations()` finds a misplaced quote, rewrite the answer's citation to the source the quote is really in. When is that safe, and when isn't it?
3. **A citation scorecard.** Run all 33 Week 1 questions through prompt v3 and count how often each check fails. Which mistake does your model make most?

### Level 3

1. **Words to numbers.** Extend Day 15's number check so "thirty", "two months" and "half an hour" are compared too. How many of the 8 unsupported claims does it catch now? How many false alarms on the 24 supported ones?
2. **An NLI check.** Use a small natural-language-inference cross-encoder (for example `cross-encoder/nli-deberta-v3-small` with the `sentence-transformers` package) and use it to label each (claim, best sentence) pair as entailment, neutral or contradiction. How many unsupported claims does it catch?
3. **Sentence-level retrieval.** Attribution worked best on single sentences. Try a "sentence window" retriever: index sentences, return the sentence plus its neighbours. Compare hit@3 and context size with v1.6's parents.

Share your solutions in [`community-solutions/day-16/<your-username>/`](../community-solutions/README.md).

## Recap

- Citations turn "trust me" into "check me", and tell you whether a wrong answer came from retrieval or generation.
- **Number the sources** in the context and have the model cite `[n]` after every sentence (prompt v3). Short numbers are cheap and hard to get wrong; code maps them back to file, section and page.
- **Check citations in code**: every `[n]` exists, every sentence has one, and every quote is in the source it names. A citation to the wrong source is worse than none.
- **Compute citations** when the model doesn't give them: on 24 paraphrased claims, vectors over sentences found the right section every time.
- **Attribution finds where a claim would come from, not whether it's true.** A wrong number on the right topic attributes perfectly. Checking that a source actually *supports* a sentence needs a judge.
- **Ask My Docs v1.8** cites, checks its citations, lists only the sources it used, and can compute citations for any answer.

🎉 **Great job!** Your assistant now shows its work. Tomorrow: **evaluating RAG answers**, with metrics for faithfulness and relevance, and an LLM as the judge that finally catches what string checks can't.

---

<div align="center">

[← Day 15](../15_Day_Grounded_Prompts_and_I_Dont_Know/README.md) · [🏠 Home](../README.md) · [Day 17 →](../17_Day_Evaluating_RAG/README.md)

⭐ If this helped, star the repo so others can find it.

</div>
