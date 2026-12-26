<div align="center">

# 30 Days of RAG: Day 27 · Observability and Tracing

[← Day 26](../26_Day_Caching_Latency_and_Cost/README.md) · [🏠 Home](../README.md) · [Day 28 →](../28_Day_RAG_Security/README.md)

</div>

---

## 📔 Day 27

- [What you'll learn today](#what-youll-learn-today)
- [Why RAG needs tracing](#why-rag-needs-tracing)
- [Traces and spans](#traces-and-spans)
- [Your first trace](#your-first-trace)
- [Instrumenting Ask My Docs](#instrumenting-ask-my-docs)
- [Reading many traces](#reading-many-traces)
- [Answering "why?"](#answering-why)
- [Ask My Docs v2.6](#ask-my-docs-v26)
- [Tracing in production](#tracing-in-production)
- [Hands-on](#hands-on)
- [Exercises](#-exercises-day-27)
- [Recap](#recap)

## What you'll learn today

Your scorecard tells you how Ask My Docs does on questions you wrote. In production, people ask questions you didn't write, and when one of them gets a slow or wrong answer, you need to know **what happened in that request**. That's observability.

1. Learn the vocabulary: **traces**, **spans**, **attributes**, and how they nest
2. Build a small **tracer** (about 150 lines, no new packages) and trace one question end to end
3. Instrument Ask My Docs two ways: **by hand** in the pipeline, and **automatically** around library calls
4. Trace 90 searches and read them like a dashboard: **latency percentiles**, the **cost of tracing**, and a **quality signal that needs no labels**
5. Use traces to answer "why was this slow?", "what don't the documents cover?" and "why was this answer bad?", with **user feedback** tied to traces
6. Ship **Ask My Docs v2.6**: every answer traced, `:trace`, `:good` / `:bad`, `--trace`

⏱️ Time: about 1.5 hours. No new packages.

## Why RAG needs tracing

A web request that fails throws an error. A RAG answer that fails looks like a success: a fluent answer, a 200 status code, and no exception. It was wrong because:

- **retrieval** found the wrong sections (Weeks 1–2), or none that matched well,
- the **gate** refused a question it should have answered (Day 15),
- the **LLM** ignored the sources or made up a number (Days 15–16),
- the **cache** served an answer from before a document changed (Day 26),
- or the **follow-up rewrite** turned the question into a different one (Day 18).

Logs that say `answered in 1.4 s` can't tell these apart. To debug one bad answer, you need a record of every step of **that** request: what was searched for, which sections came back with which scores, what the prompt was, what the LLM replied, which checks failed. That record is a **trace**.

## Traces and spans

```mermaid
flowchart TB
    A["<b>answer</b> (root span)<br/>question · answer · cache.hit"] --> S["<b>standalone question</b><br/>strategy · standalone"]
    A --> R["<b>retrieve</b><br/>sources · scores · top_relevance · gate.refused"]
    A --> G["<b>generate</b><br/>gen_ai.request.model · input/output tokens · prompt · completion"]
    A --> C["<b>check</b><br/>check.problems"]
    R --> E["embed"]
    R --> V["vector search"]
    R --> B["bm25 search"]
    R --> K["rerank<br/>candidates · best_score"]
    classDef manual fill:#e8f1fc,stroke:#257de0,color:#1f2a37
    classDef auto fill:#e6f7f2,stroke:#00b894,color:#1f2a37
    class A,S,R,G,C manual
    class E,V,B,K auto
```

- A **trace** is one request: here, one question. It has a `trace_id`.
- A **span** is one step inside it, with a name, a start time, a duration, a status (`ok` or `error`) and **attributes**: key-value facts about what the step did. Every span has a `parent_id`, so the spans form a tree.
- The blue spans are written **by hand** in `pipeline.py`. The green ones come from **automatic instrumentation**: wrappers around library functions we don't want to edit.

This is the model **OpenTelemetry** uses, the open standard for traces. The attribute names for the LLM call (`gen_ai.request.model`, `gen_ai.usage.input_tokens`, ...) follow OpenTelemetry's semantic conventions for generative AI, which are still marked experimental. Because the shape is the same, today's traces map directly onto OpenTelemetry and the LLM observability tools built on it.

## Your first trace

[`tracing.py`](code/ask_my_docs/tracing.py) is the tracer. The whole API is two context managers:

```python
with trace("answer", exporter) as t:              # one per question
    t.root.content("question", question)
    with span("retrieve", {"retrieval.k": k}) as s:   # one per step, nested
        hits = index.search(question, k)
        s.set({"retrieval.sources": [c.label() for c, _ in hits]})
```

- `span()` finds its parent by itself (Python's `contextvars`), so nothing has to pass spans around.
- **Outside a trace, `span()` does nothing**. Instrumented code costs almost nothing when tracing is off.
- When a span ends with an exception, it records `status: error` and the message, then lets the exception carry on.
- `s.content(key, text)` stores a question, prompt or answer, or only its length and a hash if the trace was started with `capture_content=False`.

[`1_trace_one_question.py`](code/1_trace_one_question.py) answers one question inside a trace. Here it is with **no LLM running**: a failure, which is exactly when you need a trace.

```
1. The waterfall: 'Can I bring my dog to the office?'

trace ed1577114da1… · 7,819 ms · error
   answer                ██████████████████████████████   7,819 ms   ❌ SystemExit: Could not reach http://127.0.0.1:9/v1. If you use Ollama,
     retrieve            █                                  182 ms   best rerank score 2.14 · 3 sources
       embed             █                                   12 ms
       vector search     █                                   16 ms
       bm25 search       █                                  0.3 ms
       rerank            █                                  152 ms   10 candidates
     generate            █████████████████████████████    7,637 ms   ❌ SystemExit: Could not reach http://127.0.0.1:9/v1. If you use Ollama,

2. What's stored: one line of JSON per trace, in .cache/traces/day27_one_question.jsonl

   trace_id ed1577114da19858743092c39373a299 · started 2026-12-25T20:06:23.828+00:00 · 7 spans · 3,550 bytes

   retrieve  (span 7e680792d77620e7, parent b2196c84c29edb98, ok)
      retrieval.k                  3
      retrieval.filter             {'status': {'$ne': 'archived'}}
      retrieval.sources            ['zentrova_handbook.md › Office Pets', 'zentrova_visual_guide.md › Lisbon office floor plan', 'zentrova_offices.html › Visiting another office']
      retrieval.scores             [0.7719, 0.5463, 0.6766]
      retrieval.top_relevance      2.14
      gate.refused                 False

   generate  (span 83b59b477386bcca, parent b2196c84c29edb98, error)
      gen_ai.operation.name        chat
      gen_ai.request.model         llama3.2
      prompt.version               v3
      images                       0
      gen_ai.prompt                <context>\n[1] zentrova_handbook.md › Office Pets\n## Office Pets\n\nDogs … (1,306 characters)
      error                        SystemExit: Could not reach http://127.0.0.1:9/v1. If you use Ollama, make sure it is running (`ollama serve`).
```

In one glance:

- **Retrieval worked**: the right section came first, with a strong reranker score (2.14), in 182 ms.
- **The LLM call failed**, and it took **7.6 seconds** to fail. The OpenAI client retries a failed connection (twice, by default) before giving up, so an LLM that's down makes every request slow before it fails. Without the waterfall you'd see "8 seconds, then an error" and might blame the search.
- **The prompt is in the trace**, so you can rerun the exact request that failed.

## Instrumenting Ask My Docs

**By hand.** `pipeline.answer()` now wraps each step in a span and records what it did. Here's the LLM call:

```python
with span("generate", {"gen_ai.operation.name": "chat", "gen_ai.request.model": config.LLM_MODEL,
                       "prompt.version": prompt}) as s:
    s.content("gen_ai.prompt", user)
    raw, usage = ask_with_usage(user, system=PROMPTS[prompt])
    s.set({"gen_ai.usage.input_tokens": usage.get("prompt_tokens"),
           "gen_ai.usage.output_tokens": usage.get("completion_tokens")})
    s.content("gen_ai.completion", raw)
```

The `check` span records every problem the Day 15–16 checks found (quotes not in the sources, numbers not in the sources, missing citations), so a trace says not only *what* the LLM answered but *what was wrong with it*.

**Automatically.** `instrument()` wraps four library functions in spans, the way Day 26's `stage_timer()` did, but permanently and per request: the embedding call, Chroma's query, BM25's search and the reranker. Their code doesn't change. OpenTelemetry's instrumentation packages do the same for HTTP clients, databases and LLM SDKs.

What to record is a design decision. A good rule: **record what you'd need to reproduce or explain the step**. For retrieval, that's the query, `k`, the filter, the sources and their scores. For the LLM, that's the model, the prompt version, the prompt, the reply and the tokens.

## Reading many traces

One trace explains one request. Many traces explain the system. [`2_trace_the_eval_sets.py`](code/2_trace_the_eval_sets.py) plays traffic: the 61 answerable questions of Weeks 1–2, plus 29 that the documents can't answer (Day 15's off-topic questions, near misses, false premises and partial answers). It traces each search (no LLM), then reads the traces back:

```
90 searches traced → .cache/traces/day27_eval.jsonl

1. What tracing costs
   one span inside a trace         11.0 µs   (a search takes ~150,000 µs)
   one span outside a trace         2.9 µs   (instrumented code, tracing off)
   one search's trace on disk     1,600 bytes (median) → 160 MB per 100,000 searches

2. Latency per step, from the traces
   span              count       p50       p90       max   (ms)
   retrieve             90     156.3     268.7     543.0
   embed                90       8.8      20.5      48.8
   vector search        90       6.0      12.4     109.5
   bm25 search          90       0.2       0.6       5.7
   rerank               90     135.1     233.3     421.3
   slowest: 543 ms for 'What is Toggler?'

3. The best source's reranker score, by kind of question (higher = a better match)
   questions        count   median     min     max    below 0   below -5
   answerable          61     3.22  -10.44    8.76      18/61      10/61
   off-topic            8    -2.94  -10.42    3.09        5/8        4/8
   near miss           10    -3.78   -7.71    2.38       7/10       2/10
   false premise        6     1.12   -5.03    2.79        2/6        1/6
   partial              5     3.37   -4.64    5.99        1/5        0/5
```

![Left: the waterfall of a typical traced search, 156 ms in all, of which the reranker takes 136 ms; embedding takes 11 ms, vector search 7.7 ms and BM25 0.3 ms. Right: every traced search's best reranker score, by kind of question. Answerable questions have a median of 3.2; off-topic and near-miss questions have medians of -2.9 and -3.8; false-premise and partial questions score as high as answerable ones. The groups overlap.](images/trace_and_signal.png)

**Tracing is cheap.** A span costs about 11 microseconds, against a search of about 150 milliseconds: less than 0.01% per span. Storage is the real cost: 1,600 bytes per search, and several times that once the prompt and the reply are in it (3,550 bytes in script 1, without a reply). That's why production systems **sample** (below).

**Percentiles, not averages.** The p90 search takes 269 ms, 1.7 times the median. Users remember the slow ones, so track p90 or p99, per step, so you know *which* step got slower.

**A quality signal without labels.** In production you don't know which answers were right. But every trace carries the reranker's score for the best source, and questions the documents can't answer score lower: medians of **-2.9** (off-topic) and **-3.8** (near misses) against **3.2** for answerable ones. It's not a verdict on one question: 18 of 61 answerable questions also score below 0, and false premises and partial answers score as high as answerable ones, because the documents *are* about their topic. Day 15 found the same thing and left the gate off. But as a **trend** it's useful: if the share of searches with a weak best match goes from 30% to 50% in a week, users have started asking about something your documents don't cover.

## Answering "why?"

[`3_debug_with_traces.py`](code/3_debug_with_traces.py) uses the traces to answer three questions.

**Why was this request slow?** It shows the slowest traces and the step that took longest compared with its usual time:

```
   'What is Toggler?'
   trace 03f76a6935a8… · 543 ms · ok
      search                ██████████████████████████████     543 ms
        retrieve            ██████████████████████████████     543 ms   best rerank score 4.74 · 3 sources
          embed             ███                                 45 ms
          vector search       ██████                           110 ms
          bm25 search               █                          1.1 ms
          rerank                    █████████████████████      384 ms   10 candidates
   → vector search took 110 ms, 18× its median of 6.0 ms

   "hi! quick one, I'm off to a conference in Berlin next month, how much can the hotel be?"
   trace 27b98b90c330… · 456 ms · ok
      ...
          rerank              ████████████████████████████     421 ms   10 candidates
   → rerank took 421 ms, 3× its median of 135.0 ms
```

Two different causes. The first was a hiccup: a three-word question whose vector search took 18 times its usual time, most likely the machine being busy. The second is structural: a long, chatty message makes every (question, candidate) pair longer for the cross-encoder. One you'd ignore; the other you might fix by rewriting long questions first (Day 12). Without per-step timings, both are just "slow".

**What are users asking that the documents don't answer?** Sort the traces by the best source's score:

```
2. What are users asking that the documents don't answer? The 8 weakest matches of 90:
    -10.44  the app where you put receipts in                    [answerable]
    -10.42  What is the dress code?                              [off-topic]
    -10.33  Do I get a bonus for referring a friend?             [off-topic]
     -9.32  Can I park my car at the office?                     [off-topic]
     -8.92  can I work from spain for a bit                      [answerable]
     -8.66  can i bring my dog                                   [answerable]
     -8.36  my laptop got stolen what now                        [answerable]
     -8.02  Can I deploy over the Christmas holidays?            [answerable]
   (the label in brackets is what a production log wouldn't have: of the 33 searches below 0.0, 15 can't be answered from the documents)
```

The list mixes two kinds of problem, and both are worth fixing. **Content gaps**: nobody wrote down the dress code or the parking rules; that's a message for whoever owns the documents. **Search problems**: *"the app where you put receipts in"* is answerable, but its words don't match the document's; that's a candidate for query rewriting (Day 12) or a new eval question. Reviewing this list every week is one of the most useful habits a RAG team can have.

**Why was this answer bad?** Feedback is only useful if you can find what the app did. Ask My Docs v2.6 saves `:good` and `:bad` with the **trace id** of the answer, and script 3 joins them. Here's one from a session with a test LLM:

```
   👎 2026-12-25T20:02:58+00:00 trace 0129bfe1: the second sentence has no source
      question   'Can I bring my dog to the office?'
      answer     'Dogs are welcome in the Lisbon office on Tuesdays and Thursdays. [1]. FAKE second sentence'
      source [1] 0.772  zentrova_handbook.md › Office Pets
      source [2] 0.546  zentrova_visual_guide.md › Lisbon office floor plan
      source [3] 0.677  zentrova_offices.html › Visiting another office
      check      ⚠️  no citation: FAKE second sentence without a citation.
      → generation: the answer failed 1 check(s), e.g. no citation: FAKE second sentence without a citation.
```

`diagnose()` makes a first guess, in order: an error in some span; a cached answer (go find the original); the gate; a weak best match (retrieval or a content gap); failed checks (generation); and otherwise "read the answer against its sources". It's a pointer to the right part of the trace, not a verdict. Bad answers with their traces are also the best source of **new eval questions**: add them to the scorecard, and the same mistake can't come back unnoticed.

## Ask My Docs v2.6

[`4_ask_my_docs.py`](code/4_ask_my_docs.py) traces every answer: the standalone question, retrieval with its library spans, the gate, the LLM call, the checks, the judge if it's on, and cache hits.

- **`:trace`** shows the last answer's waterfall. It always works: traces are kept in memory.
- **`--trace`** also writes every trace to `.cache/traces/ask_my_docs.jsonl`, and shows each answer's trace id so users can quote it in a bug report. **`--trace-sample 0.1`** keeps 10% of traces, plus every error and every slow answer.
- **`--no-content`** keeps the length and a hash of questions, prompts and answers instead of the text.
- **`:good`** and **`:bad [comment]`** save feedback with the trace id to `.cache/traces/feedback.jsonl`.
- A small fix: v2.5 used the name `version` both for the documents' fingerprint and in `:prompt`, so switching prompts changed the cache's idea of the documents' version. v2.6 calls the fingerprint `docs_version`.

```bash
python 27_Day_Observability_and_Tracing/code/4_ask_my_docs.py --trace --cache
```

A session with a test LLM, trimmed to the tracing lines (the generate time and tokens come from the test LLM, not a real model):

```
❓ Can I bring my dog to the office?
   ...
   ⏱ retrieve 170 ms (rerank 148 ms) · generate 0.2 s · 692 prompt tokens · 🧵 trace 0129bfe1

❓ :trace
trace 0129bfe1ad37… · 409 ms · ok
   answer                ██████████████████████████████     409 ms
     standalone question █                                  0.0 ms
     retrieve            █████████████                      170 ms   best rerank score 2.14 · 3 sources
       embed             █                                   15 ms
       vector search      █                                 6.5 ms
       bm25 search        █                                 0.2 ms
       rerank             ███████████                       147 ms   10 candidates
     generate                        █████████████████      235 ms   692 in / 7 out tokens
     check                                            █     2.4 ms   1 check problem

❓ :bad the second sentence has no source
   📝 thanks: saved for trace 0129bfe1

❓ can I bring my dog to the office
   ...
   ⚡ from the cache (exact): no search, no LLM call · 🧵 trace 8ac31718

❓ :trace
trace 8ac31718f7bf… · 0.5 ms · ok
   answer                ██████████████████████████████     0.5 ms   cache hit (exact)
     standalone question   ████████████                     0.2 ms
```

The second trace is what a cache hit looks like: no retrieve span, no generate span, half a millisecond. If that answer was wrong, the trace tells you to look for the trace of the answer it reused.

## Tracing in production

**Use a standard.** Today's tracer is small, so you can read every line of it. In production, use **OpenTelemetry**: its SDK has the same `span` context manager, real exporters, and context that follows a request across processes and services. Send the traces to a backend that stores and searches them: general ones (Jaeger, Grafana Tempo, your cloud's tracing) or LLM-focused ones (Langfuse, Arize Phoenix, LangSmith and others), which show prompts, tokens and feedback next to the spans. Day 22's frameworks have tracing built in for this reason.

**Sample.** Keeping every trace of a busy app is expensive. **Head sampling** decides when the request starts (keep 10%). **Tail sampling** decides at the end, so it can keep every error, every slow request and every answer someone rated, and a sample of the rest. `JsonlExporter(sample=0.1)` does a simple version of the second.

**Mind what you store.** A trace with content holds what users asked and what your documents say: personal data, salaries, health questions. Decide what to capture (`capture_content=False` keeps lengths and hashes), who can read traces, and how long to keep them. Traces are data your security and privacy rules apply to. Day 28 is about security.

**Alert on what matters.** p90 latency per step, the error rate per span, the share of refusals, the share of weak best matches, cache hit rate, tokens per answer, and the share of `:bad` ratings. Each is one query over the traces.

**Close the loop.** Traces show what happened; the scorecard (Day 21) makes sure it doesn't happen again. Bad answers from production become eval questions; Day 29 runs the scorecard on every change.

## Hands-on

From the repo root:

1. **One trace:** `python 27_Day_Observability_and_Tracing/code/1_trace_one_question.py`, with and without your LLM running. Then add `--no-content` and compare what's stored.
2. **Many traces:** `python 27_Day_Observability_and_Tracing/code/2_trace_the_eval_sets.py`
3. **Debugging:** chat with `python 27_Day_Observability_and_Tracing/code/4_ask_my_docs.py --trace`, rate a few answers with `:good` and `:bad`, then run `python 27_Day_Observability_and_Tracing/code/3_debug_with_traces.py`.
4. **The chart:** `python assets/scripts/make_day27_visuals.py`

## 💻 Exercises: Day 27

### Level 1

1. Run the app with `--memory condense` and ask a follow-up. The condense LLM call is inside the "standalone question" span. Give it its own span with the tokens it used.
2. Add the reranker's score of every source (not only the best) to the `retrieve` span, and show it in the waterfall.
3. With `--trace-sample 0.2`, ask 20 questions. How many traces were written, and why might it be more than 4?

### Level 2

1. **Trace the agent.** The agent's searches are spans, but its LLM calls aren't. Add a span per step of `run_agent()` (Day 24) with the action, the tool's input and the observation's length. What does a trace of a 4-step run look like?
2. **A daily report.** Write a script that reads `ask_my_docs.jsonl` and prints, per day: requests, p50 and p90 latency, the share of weak best matches, refusals, cache hits and `:bad` ratings.
3. **Feedback to eval.** Turn every `:bad` trace into a draft eval item (question, the sources it got, an empty `evidence` field for a person to fill in) in a new JSONL file.

### Level 3

1. **OpenTelemetry.** Install `opentelemetry-sdk`, replace `trace()` and `span()` with OpenTelemetry's tracer, and export to the console, then to a local backend such as Jaeger or Phoenix. Keep the attribute names. What did you get for free?
2. **Tail sampling.** Change `JsonlExporter` so it also always keeps traces that failed a check or were refused, and samples the rest at 5%. Simulate 1,000 requests: how many traces do you keep, and do you still have every bad one?
3. **A drift alarm.** Split script 2's traffic into "week 1" (answerable questions only) and "week 2" (a mix with the unanswerable ones). Write a check that compares the share of weak best matches and raises an alarm when it rises by more than 10 points. How many questions does each week need before the alarm is reliable?

Share your solutions in [`community-solutions/day-27/<your-username>/`](../community-solutions/README.md).

## Recap

- A RAG answer can be wrong without any error, so you need a **trace** of every request: a tree of **spans**, each a timed step with **attributes** about what it did.
- Instrument **by hand** where it's your code (retrieve, generate, check) and **automatically** around libraries (embedding, vector search, BM25, the reranker). Record what you'd need to **reproduce or explain** each step.
- Tracing is cheap in time (about **11 µs per span**) and costs mostly **storage**, which is why production systems **sample**, keeping every error and slow request.
- Read traces in bulk for **percentiles per step**, and for a **quality signal without labels**: the best source's reranker score is lower for questions the documents can't answer. It's a trend to watch, not a verdict on one question.
- Traces answer "why?": which step was slow, which questions the documents don't cover, and, with **feedback tied to trace ids**, what went wrong in a bad answer.
- Traces hold user data: decide what to capture, who can read it, and how long to keep it.

🎉 **Great job!** You can now see inside every answer. Traces also showed something worrying: whatever a user types, and whatever a document says, ends up in the LLM's prompt. Tomorrow: **RAG security**, where you'll attack Ask My Docs with prompt injection hidden in documents, and make sure users only see the documents they're allowed to.

---

<div align="center">

[← Day 26](../26_Day_Caching_Latency_and_Cost/README.md) · [🏠 Home](../README.md) · [Day 28 →](../28_Day_RAG_Security/README.md)

⭐ If this helped, star the repo so others can find it.

</div>
