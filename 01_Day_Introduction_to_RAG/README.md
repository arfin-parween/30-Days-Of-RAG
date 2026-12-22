<div align="center">

# 30 Days of RAG: Day 1 · Introduction to RAG

[🏠 Home](../README.md) · [Day 2 →](../02_Day_Tokens_Context_Windows_and_Prompting/README.md)

</div>

---

## 📔 Day 1

- [What you'll learn today](#what-youll-learn-today)
- [The problem: LLMs don't know your data](#the-problem-llms-dont-know-your-data)
- [What is RAG?](#what-is-rag)
- [RAG vs fine-tuning vs long prompts](#rag-vs-fine-tuning-vs-long-prompts)
- [Setup](#setup)
- [Hands-on: from no RAG to a tiny RAG](#hands-on-from-no-rag-to-a-tiny-rag)
- [Exercises](#-exercises-day-1)
- [Recap](#recap)

## What you'll learn today

By the end of Day 1 you will:

1. Understand why LLMs make things up when asked about your own data
2. Know what the **R**, the **A** and the **G** in RAG stand for
3. Have a working LLM setup (free, on your own machine if you want)
4. Build your first tiny RAG: about 60 lines of plain Python, no frameworks

⏱️ Time: about 1 hour.

## The problem: LLMs don't know your data

A Large Language Model (LLM) like Llama, GPT or Claude learns from a huge snapshot of public text. That gives it three limits:

| Limit | Example |
|-------|---------|
| **Knowledge cutoff** | It doesn't know about events after its training ended. |
| **No private data** | It has never seen your company wiki, your notes or your PDFs. |
| **Hallucination** | When it doesn't know, it often answers anyway, confidently and wrongly. |

The third one is the dangerous one. Ask a model about your company's leave policy and it may give you a plausible number that is simply invented.

## What is RAG?

**Retrieval-Augmented Generation (RAG)** fixes this by looking up the relevant facts *first* and giving them to the model together with the question.

Think of an open-book exam. The student (the LLM) is smart but can't remember everything. RAG hands them the right page of the textbook before they answer.

```mermaid
flowchart LR
    Q[❓ Question] --> R[🔎 Retrieve<br/>find relevant text]
    D[(📚 Your documents)] --> R
    R --> A[🧩 Augment<br/>question + found text]
    A --> G[🤖 Generate<br/>LLM writes the answer]
    G --> Ans[✅ Grounded answer]
```

| Step | What happens | What you'll learn later |
|------|--------------|-------------------------|
| **R**etrieve | Search your documents for the parts that match the question | Embeddings, vector DBs, hybrid search, rerankers (Days 3–13) |
| **A**ugment | Put those parts into the prompt as context | Prompt design, citations (Days 15–16) |
| **G**enerate | The LLM answers using that context | Evaluation, guarding against made-up answers (Days 17+) |

The best part: you don't retrain the model. Update a document and the next answer uses the new version.

### Where this course is going

Today you'll build the simplest possible version of this pipeline. Over the next 29 days, every box gets upgraded:

<p align="center">
  <img src="../assets/rag_architecture.svg" alt="Ask My Docs architecture: indexing (load, chunk, embed, store) and querying (embed, search, prompt, LLM, answer with citations)" width="100%">
</p>

## RAG vs fine-tuning vs long prompts

| Approach | Good for | Weak at |
|----------|----------|---------|
| **Paste everything into the prompt** | One short document | Large collections: slow, expensive, and hits the context limit |
| **Fine-tuning** | Teaching a style, format or skill | Adding facts that change often; costly to redo |
| **RAG** | Answering from large, changing, private knowledge | Needs good retrieval, which is what this course is about |

In practice they are often combined, but RAG is usually the first tool to reach for when the problem is "the model doesn't know our stuff."

## Setup

### 1. Get the code

```bash
git clone https://github.com/<your-username>/30-Days-Of-RAG.git
cd 30-Days-Of-RAG
```

(Fork the repo first so you can push your own solutions.)

### 2. Create a virtual environment

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

You need Python 3.10 or newer.

### 3. Choose an LLM

Copy the example config:

```bash
cp .env.example .env        # Windows: copy .env.example .env
```

Then pick one option inside `.env`:

- **Ollama (recommended, free, private).** Install from [ollama.com](https://ollama.com), then run `ollama pull llama3.2`. The default `.env` already points at it. Any newer model you have pulled works too: change `LLM_MODEL`.
- **Groq (free tier, no GPU needed).** Create a key at [console.groq.com](https://console.groq.com/keys) and uncomment option B.
- **OpenAI (paid).** Uncomment option C and add your key.

All three speak the same OpenAI-compatible API, so the course code is the same whichever you choose.

> ⚠️ Never commit your `.env` file. It is already in `.gitignore`.

## Hands-on: from no RAG to a tiny RAG

All of today's code is in [`code/`](code/). Run the scripts from the repo root.

Our data is the handbook of **Zentrova Labs**, a fictional company: [`data/zentrova_handbook.md`](../data/zentrova_handbook.md). Because it is made up, no model has seen it, so any correct answer must come from our retrieval. This handbook is the start of **Ask My Docs**, the app you'll grow over the next 30 days.

### Step 1: Say hello

```bash
python 01_Day_Introduction_to_RAG/code/1_hello_llm.py
```

If you see an answer, your setup works. If not, check the error message: it tells you whether `.env` is missing or Ollama isn't running.

### Step 2: Ask without RAG

```bash
python 01_Day_Introduction_to_RAG/code/2_without_rag.py
```

We ask three questions about Zentrova Labs. Look closely at the answers. Some models say "I don't know"; many invent a policy that sounds real. **That is hallucination**, and it is why RAG exists.

### Step 3: Give the model the document

```bash
python 01_Day_Introduction_to_RAG/code/3_with_context.py
```

Now we paste the whole handbook into the prompt. The answers become correct: 34 days, 1,150 euros, and no cats.

This is already "augmented generation", but notice the last line it prints. We send the *entire* handbook with every question. With 10,000 pages that would be slow, expensive, and too large for the model's context window. We need to send only the relevant part.

### Step 4: Your first tiny RAG

```bash
python 01_Day_Introduction_to_RAG/code/4_tiny_rag.py "Can I bring my dog to the office?"
```

Example output (your model's wording will differ):

```
[R] Retrieved section: 'Office Pets' (matched 2 words)
[A] Prompt size: 290 characters
[G] Answer: Yes, dogs are welcome in the Lisbon office on Tuesdays and Thursdays...
```

Open [`4_tiny_rag.py`](code/4_tiny_rag.py) and read it. It is short. The three steps map directly onto code:

```python
# R: retrieve the section that shares the most words with the question
title, body, score = retrieve(question, sections)

# A: augment the prompt with only that section
prompt = f"Context:\n## {title}\n{body}\n\nQuestion: {question}"

# G: generate the answer
answer = ask(prompt, system=system)
```

The retriever is deliberately simple: it splits the handbook at each `##` heading and picks the section with the most words in common with your question. It works surprisingly often. In the exercises you'll find where it breaks, and on Day 3 you'll replace it with embeddings, which match by *meaning* instead of exact words.

## 💻 Exercises: Day 1

### Level 1

1. Run `2_without_rag.py` and `3_with_context.py`. Write down which answers were hallucinated.
2. Run `4_tiny_rag.py` with three questions of your own about the handbook.
3. In one sentence each, explain the R, the A and the G in your own words.

### Level 2

1. Ask `4_tiny_rag.py`: *"Can I bring my kitten?"* and then *"Can I bring my dog to work?"* Which sections come back? Why does keyword matching fail on each?
2. Ask a question the handbook can't answer, such as *"What is the CEO's name?"* Does the model say it doesn't know? Try removing the `system` prompt and compare.
3. Change `retrieve()` to return the **top 2** sections instead of 1. Which questions get better answers?

### Level 3

1. Replace the handbook with a document of your own (your notes, a project README, a policy) and make `4_tiny_rag.py` work on it.
2. Count roughly how many characters `3_with_context.py` sends per question versus `4_tiny_rag.py`. If a model charged per character, how much cheaper is the tiny RAG?
3. Write 5 question-and-answer pairs about the handbook and check how many the tiny RAG gets right. Keep this list. It is the seed of the evaluation set you'll build on Day 6.

Share your solutions in [`community-solutions/day-01/<your-username>/`](../community-solutions/README.md).

## Recap

- LLMs don't know your private data, and they often guess instead of saying so.
- **RAG = Retrieve the relevant text, Augment the prompt with it, Generate the answer.**
- Pasting a whole document works for small files but doesn't scale.
- Your first RAG used keyword overlap. It breaks on synonyms, which is the problem Day 3 solves.

🎉 **Congratulations!** You've finished Day 1. Tomorrow: why "paste everything" breaks down, in numbers (tokens and context windows).

---

<div align="center">

[🏠 Home](../README.md) · [Day 2 →](../02_Day_Tokens_Context_Windows_and_Prompting/README.md)

⭐ If this helped, star the repo so others can find it.

</div>
