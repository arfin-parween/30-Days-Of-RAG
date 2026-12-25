<div align="center">

# 30 Days of RAG: Day 24 · Agentic RAG

[← Day 23](../23_Day_GraphRAG_and_Knowledge_Graphs/README.md) · [🏠 Home](../README.md) · [Day 25 →](../25_Day_RAG_over_MCP/README.md)

</div>

---

## 📔 Day 24

- [What you'll learn today](#what-youll-learn-today)
- [From a pipeline to a loop](#from-a-pipeline-to-a-loop)
- [Tools and actions](#tools-and-actions)
- [One question, step by step](#one-question-step-by-step)
- [What goes wrong in a loop](#what-goes-wrong-in-a-loop)
- [Measuring it](#measuring-it)
- [Ask My Docs v2.3](#ask-my-docs-v23)
- [When to use an agent](#when-to-use-an-agent)
- [Hands-on](#hands-on)
- [Exercises](#-exercises-day-24)
- [Recap](#recap)

## What you'll learn today

Every pipeline you've built runs the same steps for every question: retrieve, then answer. Yesterday's graph made retrieval smarter, but the steps stayed fixed. Today the LLM decides the steps.

1. Turn the pipeline into a **loop**: at each step the LLM picks an **action** (search, look up the graph, calculate, answer) and sees what it returns
2. Write the **tools** and the **action format**, and validate every action like the structured outputs of Day 19
3. Follow one multi-hop question **step by step**, including a calculation the LLM must not do in its head
4. Build the **limits** every agent loop needs, and watch them catch loops, wandering, broken replies and invented sources
5. Measure what the extra steps **buy and cost**, and add an agent mode to the app: **Ask My Docs v2.3**

⏱️ Time: about 2 hours. No new packages: the agent is about 250 lines of Python in [`agent.py`](code/ask_my_docs/agent.py).

## From a pipeline to a loop

A pipeline is a straight line. An agent is a loop with the LLM at the top:

```mermaid
flowchart LR
    Q([Question]) --> LLM{"LLM picks<br/>the next action"}
    LLM -- "search" --> S["Ask My Docs index<br/>(v2, Days 10-13)"]
    LLM -- "graph" --> G["Knowledge graph<br/>(Day 23)"]
    LLM -- "calculate" --> C["Arithmetic,<br/>done by code"]
    S --> O["Observation,<br/>added to the scratchpad"]
    G --> O
    C --> O
    O --> LLM
    LLM -- "answer" --> A([Answer + checks])
    classDef t fill:#e8f1fc,stroke:#257de0,color:#1f2a37
    class S,G,C t
```

At every step the LLM gets the question plus the **scratchpad**: every action so far and what it returned. This pattern is called **ReAct** (reason + act): think, act, observe, repeat. Two things change compared to Ask My Docs v2:

- **The LLM writes the queries.** For *"Within how many days must I claim my new keyboard and mouse?"*, the first search finds *Accessories* ("expense them in Ledgerly"). An agent can read that and search for *"Ledgerly expense deadline"* next. That second query is the hop that similarity search couldn't make on Day 23.
- **The LLM decides when it's done.** One search for an easy question, three for a hard one, a calculation if the answer needs one.

## Tools and actions

The agent has four actions. Each step is one JSON object, validated against a Pydantic model, with one retry if the reply doesn't match (the `ask_structured()` of Day 19):

```python
class Action(BaseModel):
    thought: str
    tool: Literal["search", "graph", "calculate", "answer"]
    input: str
```

| Tool | Input | Returns |
|------|-------|---------|
| `search` | a short query | up to 3 sections from the v2 index, numbered [1], [2], ... A section keeps its number for the whole question |
| `graph` | an entity, or `tools`, `people`, `courses`, `teams` | every fact the Day 23 graph has about it, as one numbered source |
| `calculate` | arithmetic | the result, computed by code |
| `answer` | the final answer, citing source numbers | (ends the loop) |

The system prompt describes the tools and four rules. The first rule does the most work:

```
1. Search before you answer. If a section points to another fact (a role, a tool, a
   place, another policy), search for that fact next.
2. Search with short queries that name what you're looking for, not the whole question.
3. Don't repeat an action. When you have the facts you need, answer.
4. Use only facts from the observations, and cite the source number of each one.
```

**Why JSON in the text, not native tool calling?** OpenAI-compatible APIs also have a `tools` parameter, and models trained for it use it more reliably. But not every model and provider supports it, and JSON in the reply works with any of them, validated by the code you wrote on Day 19. Swapping in native tool calling is a Level 3 exercise; the loop doesn't change.

**Why a calculator?** LLMs are unreliable at arithmetic, and Day 15's number check would flag a correct computed number as "not in the sources". `calculate()` parses the expression with Python's `ast` module and allows numbers and `+ - * / % ( )`, nothing else. **Never `eval()` what an LLM wrote**: an LLM's output is untrusted input, and `eval()` runs any Python at all.

## One question, step by step

[`1_the_agent_loop.py`](code/1_the_agent_loop.py) runs one question through the loop and prints every step. With your LLM configured, your LLM picks the actions. Without one (or with `--replay`), it replays the handwritten plan for the question from [`data/eval/agent_plans.jsonl`](../data/eval/agent_plans.jsonl) through the same tools, so the observations below are real:

```
🤖 replaying the handwritten plan (no LLM)
❓ If I book the classroom course in Berlin, how much of my yearly learning budget is left?

Step 1  💭 (replayed)
   ▶ search: classroom course in Berlin price
      [1] zentrova_training_catalogue.pdf › Courses · p. 1
      [2] zentrova_travel_policy.pdf › Hotels · p. 1-2
      [3] zentrova_offices.html › Office directory

Step 2  💭 (replayed)
   ▶ search: yearly learning budget
      [4] zentrova_handbook.md › Learning Budget
      [5] zentrova_training_catalogue.pdf › Booking a course · p. 1
      [1] zentrova_training_catalogue.pdf › Courses · p. 1 (seen above)

Step 3  💭 (replayed)
   ▶ calculate: 1150 - 1100
      1150 - 1100 = 50

Step 4  💭 (replayed)
   ▶ answer: (replay: no LLM wrote an answer)

⏹  stopped: answered

   💸 4 LLM calls · 3 tool calls · 11,569 characters sent to the LLM in all · 1.6 s
```

Three things to notice:

- **Sources keep their numbers.** The second search found *Courses* again; it stays [1] and isn't sent twice. The final answer can cite [1] and [4] across steps.
- **The calculation is a step.** "50" appears in no document. It's grounded by the `calculate` observation, so the answer check counts calculation results as context.
- **The cost.** Four LLM calls, and 11,569 characters in all, because every call re-sends the growing scratchpad. A v2 answer takes one call, with about 3,500 characters on average (script 2 below).

## What goes wrong in a loop

An LLM in a loop can fail in ways a pipeline can't. `run_agent()` is ordinary code, and its limits are ordinary `if` statements. [`3_guardrails.py`](code/3_guardrails.py) plays each failure with a scripted policy, so it runs the same every time, through the real loop and tools:

```
The loop's limits:

   Repeats the same search        1 tool calls, 3 LLM calls  →  stopped: repeated an action twice
   Never decides to answer        6 tool calls, 6 LLM calls  →  stopped: step limit (6 steps)
   Reads too much                 3 tool calls, 3 LLM calls  →  stopped: context budget (4,000 characters)
   Replies with no valid action   0 tool calls, 2 LLM calls  →  stopped: invalid reply after 2 attempts: no JSON object found in the reply
   Cites a source it never saw    1 tool calls, 2 LLM calls  →  stopped: answered
                                  ⚠️  cites missing source [4]
   Invents a number               1 tool calls, 2 LLM calls  →  stopped: answered
                                  ⚠️  number not in any source: 6
   Answers without looking        0 tool calls, 1 LLM calls  →  stopped: answered
                                  ⚠️  cites missing source [1]
                                  ⚠️  number not in any source: 30
                                  ⚠️  answered without looking anything up

The calculator runs arithmetic, nothing else:

   1150 - 1100                          → 1150 - 1100 = 50
   1,150 - 2 * 190                      → 1150 - 2 * 190 = 770
   (55 + 42) * 3                        → (55 + 42) * 3 = 291
   1150 / 0                             → Error: division by zero. Use only numbers and + - * / % ( ).
   2 ** 1000000                         → Error: not allowed: BinOp(left=Constant(value=2), op=Pow(), . Use only numbers and + - * / % ( ).
   __import__('os').system('del *')     → Error: not allowed: Call(func=Attribute(value=Call(func=Name. Use only numbers and + - * / % ( ).
   open('.env').read()                  → Error: not allowed: Call(func=Attribute(value=Call(func=Name. Use only numbers and + - * / % ( ).
```

The limits, in the order the loop checks them:

| Limit | Default | Why |
|-------|---------|-----|
| Step limit | 6 steps | An agent that never feels ready to answer runs until your budget does |
| Invalid reply | 1 retry | The error is sent back once (Day 19); after that, stop instead of guessing |
| Repeated action | 1 warning | The first repeat gets "You already did exactly this", the second stops the run |
| Context budget | 12,000 characters | Every observation is re-read at every later step, so cost grows faster than the steps |
| Citations and numbers | after the answer | The same checks as every Ask My Docs answer (Days 15–16) |

A tool's errors are observations too: when the calculator rejects an expression, the agent reads why and can try again.

The number check has a known weakness, and the agent inherits it. It asks whether each number in the answer appears *anywhere* in the sources, and the office directory alone contains 3, 4, 5, 8 and more. "Dogs are welcome on 3 days a week" would have passed. That's why the script uses 6. It catches invented numbers that appear nowhere, not wrong numbers that happen to appear somewhere (Day 17's judge is for those).

## Measuring it

An agent's quality depends on its LLM, and you may not have one connected while you read this. So [`2_replay_the_plans.py`](code/2_replay_the_plans.py) measures the **upper bound**, like Day 23's handwritten graph: a handwritten plan for each of the 17 Day 23 questions (what a good agent would do), replayed through the real tools.

```
Per question (multi-hop: sections needed; global: items or sections):

                                                                        v2  +graph  agent  agent steps
   Who do I tell if I want to bring my dog to the Lisbon office?       1/2     2/2    2/2  search → search → answer
   Who do I tell if I bring a guest to the Berlin office?              2/2     2/2    2/2  search → search → answer
   Within how many days must I claim my new keyboard and mouse?        1/2     2/2    2/2  search → search → answer
   ...
   If I book the classroom course in Berlin, how much of my yearl      2/2     2/2    2/2  search → search → calculate → answer
   ...
   Who provides the security training every new employee must com      1/2     2/2    2/2  search → search → answer
   Which internal tools and apps does Zentrova use?                   4/10   10/10  10/10  graph → answer
   Which people are named in the documents?                           5/11   11/11  11/11  graph → answer
   What do the documents say about Lisbon?                            3/11    8/11   8/11  graph → search → answer
   What is the security team responsible for?                          3/3     3/3    3/3  graph → search → answer

                  multi-hop        global  LLM calls  tool calls   context  LLM reads
                   complete         found     (mean)      (mean)   (chars)    (chars)
v2                    10/13         15/35        1.0         1.0     1,767      3,490
v2 + graph            13/13         32/35        1.0         1.0     2,613      4,408
agent (plans)         13/13         32/35        2.9         1.9     2,542      8,084
```

<p align="center">
  <img src="images/agent_vs_pipelines.png" alt="Four bar charts comparing Ask My Docs v2, v2 with the knowledge graph, and an agent replaying handwritten plans. Multi-hop questions with both sections: 10 of 13, 13 of 13, 13 of 13. Global items found: 15 of 35, 32 of 35, 32 of 35. LLM calls per question: 1.0, 1.0, 2.9. Characters the LLM reads per question: 3,490, 4,408, 8,084." width="900">
</p>

What it says:

- **A well-planned agent reaches 13/13 multi-hop questions with search alone.** No graph was built for those plans: the second query ("Ledgerly expense deadline", "Lisbon office manager") does what the graph did on Day 23. That's the agent's real advantage: it adapts to the question at **question time**, without building anything up front.
- **On global questions the agent is only as good as its tools.** Its plans use the graph tool, so it scores what the graph scores. Without it, an agent would need many searches to list ten tools, and would still miss some.
- **It costs about three times the LLM calls, and 2.3 times the reading.** 8,084 characters per question against 3,490 for v2, because each step re-reads everything before it. More calls also means more latency: each one waits for the LLM.
- **This is the upper bound.** A real agent writes worse queries than the plans, sometimes answers after the first search, and sometimes wanders. A small local model will fall further below it than a large one. The only way to know is to run the same 17 questions with your LLM, and that's the first Level 2 exercise.

So on this eval set, Day 23's pipeline gives the same retrieval as a perfect agent for one LLM call. The agent earns its cost when questions are **unpredictable**: when you can't build a graph for every kind of connection, or when a question needs a calculation, a different tool, or a second look that no fixed pipeline anticipated.

## Ask My Docs v2.3

[`4_ask_my_docs.py`](code/4_ask_my_docs.py) gets an agent mode:

- `--agent` (or `:agent on` while chatting) answers with the loop; `:agent off` goes back to one search
- every step is shown, with the sources it found and their numbers
- the answer gets the citation and number checks, then a cost line
- `:steps` prints the full scratchpad of the last run, observations included

```
❓ If I book the classroom course in Berlin, how much of my yearly learning budget is left?
   1. search: classroom course in Berlin price
      → [1] zentrova_training_catalogue.pdf › Courses · p. 1
      → [2] zentrova_travel_policy.pdf › Hotels · p. 1-2
      → [3] zentrova_offices.html › Office directory
   2. search: yearly learning budget
      → [4] zentrova_handbook.md › Learning Budget
      → [5] zentrova_training_catalogue.pdf › Booking a course · p. 1
      → [1] zentrova_training_catalogue.pdf › Courses · p. 1 (seen above)
   3. calculate: 1150 - 1100
      → 1150 - 1100 = 50
   ⏹  answered

💬 Kubernetes Fundamentals, the classroom course in Berlin, costs 1,100 euros [1]. The yearly learning budget is 1,150 euros [4], so 50 euros are left [4].

   ✅ citations: cited [1, 4]
   ✅ no unsupported numbers
      [1] zentrova_training_catalogue.pdf › Courses · p. 1
      [4] zentrova_handbook.md › Learning Budget
   💸 4 LLM calls · 3 tool calls · 11,569 characters sent to the LLM
```

*(An example. The steps are the handwritten plan and the sources each step found are real; the answer is an example, and your model may choose different steps.)*

The package is now **v2.3**: v2.2 plus `agent.py`. The agent searches the same index as v2, without the graph wrapper (the graph is one of its tools), and follow-ups are rewritten into standalone questions before the agent sees them (Day 18).

## When to use an agent

| | Pipeline (v2, v2 + graph) | Agent |
|---|---|---|
| LLM calls per question | 1 | 2–6 |
| Latency | one retrieval, one generation | one LLM call per step |
| Behaviour | the same steps every time: easy to test and debug | different steps for different questions |
| Multi-hop | only connections you built in (the graph) | follows connections it reads |
| New kinds of question | need new code | can combine the tools it has |
| Failure modes | wrong retrieval | wrong retrieval, plus loops, wandering, bad queries |

**Start with a pipeline.** Most questions to a document assistant are one-hop, and a pipeline answers them with one call, the same way every time. Reach for an agent when your eval set shows questions a pipeline can't answer, and when you can afford more calls. A common middle ground is a **router**: one cheap LLM call (or a rule, like Day 23's `global_facts()`) picks a fixed pipeline for each question, and only the hard ones go to the agent.

Frameworks like LangGraph and LlamaIndex's agents implement this loop, with state, retries and tracing. After today you know what's inside them, and which limits to check they have.

## Hands-on

From the repo root:

1. **The loop, replayed:** `python 24_Day_Agentic_RAG/code/1_the_agent_loop.py --replay`. Try `"Who do I tell if I want to bring my dog to the Lisbon office?"` as an argument.
2. **The loop, with your LLM:** the same without `--replay`, and with any question you like. Compare its steps with the plan.
3. **What goes wrong:** `python 24_Day_Agentic_RAG/code/3_guardrails.py`
4. **Measured:** `python 24_Day_Agentic_RAG/code/2_replay_the_plans.py`
5. **The app:** `python 24_Day_Agentic_RAG/code/4_ask_my_docs.py --agent`. Ask a multi-hop question, then type `:steps`.

## 💻 Exercises: Day 24

### Level 1

1. Write a plan for a new multi-hop question, add it to `agent_plans.jsonl` and to `graph_questions.jsonl`, and run script 2. Does one search already get it?
2. Set `MAX_STEPS` to 2 and rerun script 2. Which questions break, and what does the loop report?
3. Add `min()` and `max()` to the calculator, so "the cheaper of the two courses" works. Keep everything else forbidden, and add a test to script 3.

### Level 2

1. **The real agent.** Write `5_agent_eval.py`: run `run_agent()` with `llm_policy` on the 17 questions and score the sources it saw with `found()`, like script 2. How far below the handwritten plans is your model? Read the steps of the questions it missed: bad query, early answer, or wandering?
2. **Fewer tokens.** The scratchpad re-sends every section at every step. Send only the label and the first sentence of sections older than one step, and rerun the exercise above. Does quality drop? How much does "LLM reads" drop?
3. **A router.** Classify each question as one-hop, multi-hop or global with one LLM call (or rules), send one-hop questions to v2 and the rest to the agent. Measure quality and the mean LLM calls per question on the 17 questions plus the 61 of Weeks 1–2.

### Level 3

1. **Native tool calling.** Replace the JSON-in-text actions with the API's `tools` parameter (if your provider supports it). Keep `run_agent()` and the limits unchanged. Does your model make fewer invalid replies?
2. **Self-check before answering.** Add a step: before `answer` ends the loop, run the citation and number checks, and if they fail, send the problems back as an observation and let the agent fix its answer. How many of the failures in script 3 does it repair, and what does it cost?
3. **Parallel searches.** Let the agent send several queries in one action (`"input": ["Lisbon office manager", "dogs in the office"]`) and run them together. How many steps and LLM calls does it save on the multi-hop questions?

Share your solutions in [`community-solutions/day-24/<your-username>/`](../community-solutions/README.md).

## Recap

- An **agent** runs a loop: at each step the LLM picks an action (search, graph, calculate, answer) and reads what it returns. The pipeline's steps become the LLM's decisions.
- Actions are **validated JSON** (Day 19), sources keep **one number per question**, and arithmetic is done by a **calculator that parses, never `eval()`s**.
- The loop needs limits written in code: a **step limit**, a **retry** for invalid replies, **repeat detection**, a **context budget**, and the usual **citation and number checks** on the answer.
- Replaying handwritten plans (the upper bound), an agent gets **13/13 multi-hop questions with search alone**, the same as Day 23's graph pipeline, at **2.9 LLM calls** and **2.3× the reading** of v2.
- Use a pipeline by default, a router for mixed questions, and an agent for questions no fixed pipeline anticipated, then **measure your real model** against the upper bound.

🎉 **Great job!** Your RAG app can now plan its own searches. So far its tools are functions inside the app. Tomorrow: **RAG over MCP**, where Ask My Docs becomes a server that any MCP client, from Claude Desktop to an IDE, can search as a tool.

---

<div align="center">

[← Day 23](../23_Day_GraphRAG_and_Knowledge_Graphs/README.md) · [🏠 Home](../README.md) · [Day 25 →](../25_Day_RAG_over_MCP/README.md)

⭐ If this helped, star the repo so others can find it.

</div>
