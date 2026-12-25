<div align="center">

# 30 Days of RAG: Day 23 · GraphRAG and Knowledge Graphs

[← Day 22](../22_Day_RAG_with_LangChain_and_LlamaIndex/README.md) · [🏠 Home](../README.md) · [Day 24 →](../24_Day_Agentic_RAG/README.md)

</div>

---

## 📔 Day 23

- [What you'll learn today](#what-youll-learn-today)
- [What chunks can't answer](#what-chunks-cant-answer)
- [What a knowledge graph is](#what-a-knowledge-graph-is)
- [Building the graph](#building-the-graph)
- [Local search: follow the edges](#local-search-follow-the-edges)
- [Global search: every fact of one kind](#global-search-every-fact-of-one-kind)
- [Measuring it](#measuring-it)
- [Ask My Docs v2.2](#ask-my-docs-v22)
- [When GraphRAG is worth it](#when-graphrag-is-worth-it)
- [Hands-on](#hands-on)
- [Exercises](#-exercises-day-23)
- [Recap](#recap)

## What you'll learn today

Ask My Docs v2 finds the right section for 60 of the 61 Week 1–2 questions. Those questions have something in common: each answer sits in **one place**. Today is about the questions where it doesn't.

1. Find the two kinds of questions that chunks struggle with: **multi-hop** ("Who do I tell if I bring my dog to the Lisbon office?") and **global** ("Which tools does Zentrova use?")
2. Learn what a **knowledge graph** is: entities, and facts as (subject, relation, object) **triples**
3. Write one for the course documents, **validate** it against the text, and see how an LLM would **extract** one
4. Use it for retrieval: **local search** follows the edges from the entities in a question; **global search** collects every fact of one kind
5. Measure it against v2 and against the cheapest alternative, **sending more sections**, then add it to the app: **Ask My Docs v2.2**

⏱️ Time: about 2 hours. No new packages: the graph is a JSON file and about 300 lines of Python.

## What chunks can't answer

Take this question:

> **Who do I tell if I want to bring my dog to the Lisbon office?**

The handbook's *Office Pets* section says dogs must be registered with the **office manager**. It doesn't say who that is. The *Office directory*, in another document, says Lisbon's office manager is **Marta Sousa**. The answer needs both, and the question only sounds like the first one.

That's a **multi-hop** question: one fact leads to another. The second kind is a **global** question, whose answer is spread over many sections: *"Which internal tools does Zentrova use?"* There are ten, in five documents. No top-3 of anything holds them all.

[`data/eval/graph_questions.jsonl`](../data/eval/graph_questions.jsonl) has 13 multi-hop questions (each with the two sections it needs) and 4 global ones (with every item, or every section that mentions a term). [`1_what_chunks_cant_answer.py`](code/1_what_chunks_cant_answer.py) checks what v2 retrieves for them. No LLM: if the facts aren't in the context, no prompt can fix it.

```
Multi-hop questions: both sections in the top 3?

❌ 1/2  Who do I tell if I want to bring my dog to the Lisbon office?
         missing: zentrova_offices.html › Office directory  (dogs are registered with the office manager; the Lisbon office manager is in the directory)
✅ 2/2  Who do I tell if I bring a guest to the Berlin office?
❌ 1/2  Within how many days must I claim my new keyboard and mouse?
         missing: zentrova_handbook.md › Expenses  (keyboards are expensed in Ledgerly; the Expenses section gives the deadline)
✅ 2/2  How much is covered for meals on a business trip abroad?
   ...
❌ 1/2  Who provides the security training every new employee must complete within 14 days?
         missing: zentrova_training_catalogue.pdf › Courses  (the training is Lock the Lab; the catalogue names its provider)

10/13 multi-hop questions have both sections

Global questions: how much of the answer is in the top 3?

   k=3   4/10 Which internal tools and apps does Zentrova use?
   k=6   5/10 Which internal tools and apps does Zentrova use?
          missing at k=6: Beacon, Keystone, Tunnelo, Helpdesk, Wayfare

   k=3   5/11 Which people are named in the documents?
   k=6   6/11 Which people are named in the documents?
          missing at k=6: Jonas Albrecht, Priya Natarajan, Inês Carvalho, Tomasz Wróbel, Aisha Bello

   k=3   3/11 What do the documents say about Lisbon?
   k=6   6/11 What do the documents say about Lisbon?

   k=3   3/3  What is the security team responsible for?
   k=6   3/3  What is the security team responsible for?
```

Two honest surprises:

- **v2 already gets 10 of the 13 multi-hop questions.** Parent sections are big, and the bridge word is often in the question ("the city where the Kubernetes course is taught" retrieves both the course and the hotel limits). Multi-hop fails when the second hop shares **no words** with the question: nothing in "keyboard and mouse" says *Expenses*.
- **Global questions are where chunks really fail.** Doubling k to 6 finds one more tool and one more person. Similarity search ranks sections by how *similar* they are to the question, and a list question isn't similar to anything in particular. (The security team question is small enough for the top 3: not every "global" question is hard.)

## What a knowledge graph is

A knowledge graph stores facts as **triples**: *(subject, relation, object)*. The subjects and objects are **entities** (people, places, teams, tools, policies), and each fact is an **edge** between two of them:

```mermaid
graph LR
    dogs(["dogs"]) -- "are welcome in" --> lisbon(["Lisbon"])
    dogs -- "must be registered with" --> om(["office manager"])
    marta(["Marta Sousa"]) -- "is the office manager of" --> lisbon
    marta -. "signed" .- memo(["holiday closure memo"])
    lisbon -- "hotel limit is" --> h(["190 euros per night"])
    lic(["Leading Without Authority"]) -- "is taught in" --> lisbon
    classDef a fill:#e8f1fc,stroke:#257de0,color:#1f2a37
    class dogs,lisbon,om,marta,memo,h,lic a
```

Chunks keep facts **where they were written**. A graph keeps them **where they connect**: the dog rule and Marta Sousa sit in different documents, but in the graph they're two edges away, through *Lisbon*. That's what "multi-hop" means: following edges.

Every triple also records **the section it came from**. That's what makes a graph useful for RAG rather than a replacement for it: when the graph finds a fact, you can send the LLM the section that states it, and the answer can still cite its source (Day 16).

## Building the graph

[`data/graph/zentrova_graph.json`](../data/graph/zentrova_graph.json) is a knowledge graph of the course documents, **written by hand**: 84 entities and 110 triples.

```json
"entities": {
  "Marta Sousa": {"type": "Person", "aliases": []},
  "dogs":        {"type": "Policy", "aliases": ["dog"]},
  ...
},
"triples": [
  ["Marta Sousa", "is the office manager of", "Lisbon", "zentrova_offices.html", "Office directory"],
  ["dogs", "are welcome in", "Lisbon", "zentrova_handbook.md", "Office Pets"],
  ...
]
```

Why by hand? For the same reason as Day 20's handwritten image descriptions: it's the **upper bound**. It shows what retrieval gets from a graph with no extraction mistakes, so you can tell later whether a weak result comes from the idea or from the extraction.

Hand-written doesn't mean unchecked. `KnowledgeGraph.validate()` checks every triple against the documents: its section must exist, and its subject and object (or one of their aliases) must appear in that section's text. [`2_build_the_graph.py`](code/2_build_the_graph.py) runs it and explores the graph:

```
🕸️  84 entities, 110 triples, from 30 sections of 8 documents
✅ validation: 0 problems

Entities by type: Policy 15, Place 14, Tool 12, Person 11, Team 10, Equipment 7, Course 6, Company 6, Role 3
Hubs (most facts): Lisbon 12, Berlin 7, Lock the Lab 6, Tunnelo 5, Rui Matos 5, London 4

Everything the graph knows about Marta Sousa:
   Marta Sousa is the office manager of Lisbon                    zentrova_offices.html › Office directory
   holiday closure memo is signed by Marta Sousa                  zentrova_visual_guide.md › Holiday office closures

Path from dogs to Marta Sousa: 2 hops
   dogs are welcome in Lisbon                                     zentrova_handbook.md › Office Pets
   Marta Sousa is the office manager of Lisbon                    zentrova_offices.html › Office directory

Communities (label propagation, 3+ entities):
   1. (13) Dog corner, Inkwell, Inês Carvalho, Leading Without Authority, Lisbon, Marta Sousa, Northbeam, Porto, Portugal, …
   2. (8) Berlin, Germany, Jonas Albrecht, Kubelearn, Kubernetes Fundamentals, Singapore, Tunnelo, WireGuard
   3. (6) Ledgerly, daily allowance, expenses, keyboard and mouse, laptop bag, meals
   4. (4) IT desk, headset, lost equipment, webcam
   5. (4) P1, P2, P3, severity matrix
   6. (4) CTO, Data team, Rui Matos, Sofia Lindqvist
   ...
```

The **path** is the multi-hop answer, with a source for each step. The **communities** are groups of entities more connected to each other than to the rest, found by label propagation: every entity repeatedly takes the most common label among its neighbours. Community 3 is "expenses", community 5 is "incident severity": topics, found from connections alone. Microsoft's GraphRAG finds communities like these (with the Leiden algorithm) and has an LLM write a summary of each, to answer "what is this whole corpus about?".

### Extracting a graph with an LLM

On real documents, nobody writes 110 triples by hand. You ask an LLM, one section at a time. `extract_with_llm()` in [`graph.py`](code/ask_my_docs/graph.py) does it with the structured outputs of Day 19:

```python
EXTRACT_PROMPT = """You build a knowledge graph from company documents.
From the section below, extract every fact as a triple: subject, relation, object.

Rules:
1. Subjects and objects are short names copied from the text: people, places, teams, tools,
   courses, policies, numbers with their units ("190 euros per night").
2. The relation is a short verb phrase: "is the office manager of", "is taught in", "costs".
3. One fact per triple. Split "X costs 950 euros and is taught in Lisbon" into two.
4. Only facts stated in the section. Nothing from general knowledge."""
```

The reply must match an `Extraction` schema (a list of triples), and every triple whose subject or object **doesn't appear in the section** is dropped, the same grounding check as Day 19. Results are cached, so each section is read once. `2_build_the_graph.py --llm` extracts from all 45 sections and counts how many extracted triples have the same subject and object as a handwritten one.

Expect three kinds of differences when you run it: **names that don't match** ("the Lisbon office", "Lisbon" and "our office in Lisbon" become three entities, unless you merge them: that step is called **entity resolution**, and it's most of the work in real GraphRAG), **facts you'd never write** ("This guide explains how..."), and **facts it missed**. Each costs one LLM call per section to build, again every time a section changes.

## Local search: follow the edges

`KnowledgeGraph.related_sections()` turns a question into extra sections in three steps:

1. **Link** the question to entities: find every entity name or alias in it, longest first, so "Leading Without Authority" wins over a shorter name inside it. *"...bring my dog to the Lisbon office"* → `dogs`, `Lisbon`.
2. **Expand** one hop: each linked entity's neighbours. `Lisbon` → `Marta Sousa`, `Portugal`, `Inkwell`, `Tunnelo`, ...
3. **Vote** for sections: every linked entity votes 2 for each section its facts come from, every neighbour votes 1. **A vote is split over the sections an entity appears in.**

Step 3's split matters. *Lisbon* is a **hub**, with facts in 8 sections. Without the split, every question that mentions Lisbon ranked Printing, VPN and Courses almost as high as the sections it needed. With it, Lisbon gives each of its sections 2/8, while a rare entity like `dogs` gives its one section the full 2. That's **IDF** again (Day 10's BM25): a word, or an entity, that appears everywhere says little about where to look.

`GraphStore` wraps any Ask My Docs index with the same `search()` interface. It returns the index's top 3, then **up to 2 sections the graph ranks highest** that aren't already there, and says which entities led to each:

```
❓ Who do I tell if I want to bring my dog to the Lisbon office?
   [1] v2                                                   zentrova_handbook.md › Office Pets
   [2] v2                                                   zentrova_visual_guide.md › Lisbon office floor plan
   [3] v2                                                   zentrova_it_help.html › Printing
   [4] graph via Lisbon, Marta Sousa, Portugal              zentrova_offices.html › Office directory
   [5] graph via Lisbon, Marta Sousa, holiday closure       zentrova_visual_guide.md › Holiday office closures
```

The graph **appends** and never reorders, so anything v2 found is still found, in the same place.

## Global search: every fact of one kind

A global question doesn't need a better section; it needs **all the facts of one kind**. A graph has them, sorted by type. `global_facts()` recognises two patterns:

- **A list question about a type**: "Which tools...", "Which people...", "List the courses..." → every fact about every entity of that type
- **An "about" question**: "What do the documents say about Lisbon?", "What is the security team responsible for?" → every fact about that entity

The facts become **one extra chunk**, each fact with the section it came from, so the LLM can cite them and you can check them:

```
[4] knowledge graph › every tool
- Deskly is where you book a desk in another office (zentrova_offices.html › Visiting another office)
- expenses are submitted through Ledgerly (zentrova_handbook.md › Expenses)
- Wayfare is where you book flights, trains and hotels (zentrova_travel_policy.pdf › Booking Travel)
- Keystone is where you reset your password (zentrova_it_help.html › Resetting your password)
- Tunnelo uses the protocol WireGuard (zentrova_visual_guide.md › The Tunnelo VPN client)
- Beacon sends alerts (zentrova_engineering_guide.md › On-call)
- Atlas lists every service (zentrova_engineering_guide.md › Architecture)
- ...
```

20 short facts, 1,750 characters, cover all ten tools. Ten whole sections would be several times longer and still not be a list. The pattern match is deliberately simple; deciding *which kind of retrieval a question needs* is a job for an LLM router, which is where tomorrow's agentic RAG starts.

## Measuring it

[`3_graph_retrieval.py`](code/3_graph_retrieval.py) compares three setups on all 17 questions, plus the obvious alternative: if v2 misses the second section, **just send more sections**.

```
                multi-hop: both sections  global: items and sections  context chars
v2 top 3                           10/13                 15/35 (43%)          1,767
v2 top 6                           11/13                 20/35 (57%)          3,735
v2 + graph                         13/13                 32/35 (91%)          2,613

Global questions, one by one:
   Which internal tools and apps does Zentrova use?
      v2 top 3 4/10  v2 top 6 5/10  v2 + graph 10/10  graph facts only 10/10
   Which people are named in the documents?
      v2 top 3 5/11  v2 top 6 6/11  v2 + graph 11/11  graph facts only 11/11
   What do the documents say about Lisbon?
      v2 top 3 3/11  v2 top 6 6/11  v2 + graph 8/11  graph facts only 8/11
      graph: everything about Lisbon, 12 facts; still missing: zentrova_engineering_guide.md › Development Workflow, zentrova_engineering_guide.md › On-call, zentrova_visual_guide.md › The Tunnelo VPN client
   What is the security team responsible for?
      v2 top 3 3/3  v2 top 6 3/3  v2 + graph 3/3  graph facts only 3/3

The 61 questions of Weeks 1-2 (the graph only appends sections):
   v2 top 3     hit@3 60/61   context  2,760 characters
   v2 + graph   hit@3 60/61   context  2,913 characters   graph added sections to 14/61
```

<p align="center">
  <img src="images/graph_vs_chunks.png" alt="Three bar charts comparing Ask My Docs v2 with its top 3 sections, v2 with its top 6 sections, and v2 plus the knowledge graph. Multi-hop questions with both sections retrieved: 10 of 13, 11 of 13, 13 of 13. Global questions, items and sections found: 15 of 35, 20 of 35, 32 of 35. Mean context: 1,767, 3,735 and 2,613 characters." width="860">
</p>

What it says:

- **The graph finds the second hop that similarity can't.** All 13 multi-hop questions get both sections. Sending 6 sections instead of 3 finds one of the three missing ones, with **more** context than the graph adds (3,735 characters against 2,613).
- **Global questions go from 43% to 91%**, and the tools and people lists become complete. The facts alone ("graph facts only") score exactly the same: for list questions, the facts *are* the answer.
- **A graph only knows what you put in it.** Development Workflow mentions Lisbon ("no deployments after 15:00 Lisbon time"), but nobody wrote that fact down, so "everything about Lisbon" misses it. With an extracted graph, every fact the extraction misses is missing here too.
- **Nothing is free.** The graph added sections to 14 of the 61 ordinary questions, which already had their answer: about 150 extra characters per question on average. Their hit@3 can't drop (the graph only appends), but every extra section is something the LLM has to read past (Day 15's lesson about near misses).
- `--extra 3` gives the same 13/13 and 91% with more context (2,788 characters), so v2.2 adds up to 2.

## Ask My Docs v2.2

[`4_ask_my_docs.py`](code/4_ask_my_docs.py) is the Day 21 app plus the graph:

- `--graph` (or `:graph on` while chatting) wraps the index in `GraphStore`
- `:graph Lisbon` prints every fact the graph has about an entity, with its section
- the sources show which ones the graph added, and through which entities

```
📚 Ask My Docs v2.2 · data · children-200-contextual-of-sections · hybrid + rerank → parents + graph · k=3 · prompt v3 · memory last · llama3.2
Loaded 8 documents, a graph of 84 entities and 110 facts

❓ Within how many days must I claim my new keyboard and mouse?
   sources (hybrid + rerank → parents + graph):
  [1] 0.597 ████████████         via child #1  R  -6.51 (was #15)  V  -  B #6 zentrova_engineering_guide.md › Development Workflow
  [2] 0.745 ███████████████      via child #2  R  -6.81 (was #1)  V #1  B #1 zentrova_hardware.md › Accessories
  [3] 0.619 ████████████         via child #3  R  -6.90 (was #3)  V #11  B #7 zentrova_handbook.md › Remote Work
  [4] 0.000                      graph: via Ledgerly                  zentrova_handbook.md › Expenses

💬 Keyboards and mice are expensed in Ledgerly [2], and expenses must be submitted within 47 days of purchase [4].

   ✅ 2 quotes found in the sources
   ✅ citations check out
```

*(The sources are real output. The answer and the check results are an example; your model's will differ.)*

Look at the reranker scores: all three v2 sections score below −6. v2 found *Accessories* ("expense them in Ledgerly") and then had nothing better than guesses. The graph knew that Ledgerly is also in *Expenses*, the section with the deadline, and the answer can cite both.

The package is now **v2.2**: v2.1 plus `graph.py`. Without `--graph`, the app behaves exactly like v2.0.

## When GraphRAG is worth it

"GraphRAG" covers a family of approaches. What you built today is the small version: a graph next to the vector index, used to find more sections. The well-known systems go further:

- **Microsoft GraphRAG** (2024) extracts entities and relations with an LLM, finds communities, writes an LLM summary for every community, and answers global questions by reading those summaries (map-reduce). Very good at "what are the main themes?"; expensive to build, because the LLM reads every chunk and writes every summary.
- **LightRAG** and similar systems keep the graph lighter and retrieve at two levels: specific entities, and broader themes.
- **Graph databases** like Neo4j store the graph and query it with a query language (Cypher), so an LLM can translate a question into a graph query: "text-to-Cypher".

**A graph is worth it when:**

- Questions ask **how things connect**: who reports to whom, which services depend on this one, which contracts mention this supplier
- Questions ask for **everything of one kind**: every tool, every risk, every customer in Portugal
- Your documents are **about entities**: org charts, product catalogues, legal cases, research papers

**Skip it when** most questions are answered by one passage (the 61 questions of Weeks 1–2), when the documents change faster than you can re-extract, or when you haven't measured that your retriever fails. Building a good graph costs LLM calls for every section and real work on entity resolution. Run something like script 1 on your own questions first: if v2 already gets the second hop, the graph is cost without benefit.

## Hands-on

From the repo root:

1. **What chunks can't answer:** `python 23_Day_GraphRAG_and_Knowledge_Graphs/code/1_what_chunks_cant_answer.py`
2. **The graph:** `python 23_Day_GraphRAG_and_Knowledge_Graphs/code/2_build_the_graph.py`. Try `--entity Lisbon` and `--path "Lock the Lab" "Security team"`.
3. **Graph retrieval, measured:** `python 23_Day_GraphRAG_and_Knowledge_Graphs/code/3_graph_retrieval.py`, then with `--extra 1`
4. **The app:** `python 23_Day_GraphRAG_and_Knowledge_Graphs/code/4_ask_my_docs.py --graph`. Ask *"Which internal tools does Zentrova use?"* with `:graph off`, then `:graph on`.
5. **With an LLM:** `python 23_Day_GraphRAG_and_Knowledge_Graphs/code/2_build_the_graph.py --llm`

## 💻 Exercises: Day 23

### Level 1

1. Add the missing fact *"deployments are not allowed after 15:00 Lisbon time"* to the graph, run the validation, and rerun script 3. Does "What do the documents say about Lisbon?" go up?
2. Remove the vote split in `related_sections()` (use `weight` instead of `weight / len(keys)`) and rerun script 3. What happens to multi-hop recall and to the context size?
3. Write two more multi-hop questions about the course documents, with the sections they need, and check whether v2 gets them without the graph.

### Level 2

1. **Extract, then compare.** Run `2_build_the_graph.py --llm` with your model. How many extracted triples match a handwritten one? Build a graph from the extracted triples only, and rerun script 3 with it. How far below the handwritten upper bound is it?
2. **Entity resolution.** Write a function that merges extracted entities that refer to the same thing ("Lisbon office", "Lisbon", "the office in Lisbon"). Start with lowercase and stripping words like "the" and "office"; then try comparing embeddings. How many entities does it merge, and how many does it merge wrongly?
3. **A new global type.** Make "Which courses can I take?" work: it should return every course with its price and city. What did you have to add?

### Level 3

1. **Community summaries.** For each community from `communities()`, have your LLM write a three-sentence summary from its facts. Answer *"What are the main topics of these documents?"* from the summaries only, and compare with what v2's top 3 gives. This is Microsoft GraphRAG's global search, in miniature.
2. **Personalized PageRank.** Replace the two-hop vote with personalized PageRank from the linked entities (HippoRAG uses this idea). Does it rank the needed sections higher on the 13 multi-hop questions?
3. **Text-to-query.** Load the graph into a graph database or `networkx`, and have your LLM translate questions into queries over it. Which of the 17 questions can it answer without any sections at all, and how often does the generated query fail?

Share your solutions in [`community-solutions/day-23/<your-username>/`](../community-solutions/README.md).

## Recap

- Chunks answer questions whose answer sits in **one place**. **Multi-hop** questions need a second fact that shares no words with the question; **global** questions need every fact of one kind.
- A **knowledge graph** stores facts as (subject, relation, object) **triples** between **entities**. Keep the source section of every triple, so graph facts can still be cited and checked.
- Our handwritten graph (84 entities, 110 triples) is **validated** against the text and is the **upper bound**; an LLM can extract one, at one call per section, plus the hard part: **entity resolution**.
- **Local search** links the question to entities, expands one hop and votes for sections, with hubs' votes **split, like IDF**. **Global search** returns every fact of one type, or about one entity.
- v2 + graph: **13/13** multi-hop questions (v2: 10/13) and **91%** of global answers in the context (v2: 43%), with **less context than sending 6 sections**. The 61 ordinary questions don't change; their context grows by about 5%.
- A graph knows only the facts you extracted. Measure your own questions first: **GraphRAG is worth it when questions are about connections**, not by default.

🎉 **Great job!** Your RAG app can now connect facts across documents. But it still runs the same steps for every question: retrieve, then answer. Tomorrow: **Agentic RAG**, where the LLM decides what to search for, which tool to use (the index, the graph, a calculator), and when it has found enough.

---

<div align="center">

[← Day 22](../22_Day_RAG_with_LangChain_and_LlamaIndex/README.md) · [🏠 Home](../README.md) · [Day 24 →](../24_Day_Agentic_RAG/README.md)

⭐ If this helped, star the repo so others can find it.

</div>
