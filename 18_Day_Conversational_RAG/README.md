<div align="center">

# 30 Days of RAG: Day 18 · Conversational RAG (Follow-ups and Memory)

[← Day 17](../17_Day_Evaluating_RAG/README.md) · [🏠 Home](../README.md) · [Day 19 →](../19_Day_Structured_Outputs_and_Tables/README.md)

</div>

---

## 📔 Day 18

- [What you'll learn today](#what-youll-learn-today)
- [Why follow-ups break retrieval](#why-follow-ups-break-retrieval)
- [A conversation eval set](#a-conversation-eval-set)
- [Five ways to search a follow-up](#five-ways-to-search-a-follow-up)
- [Topic switches: knowing when to forget](#topic-switches-knowing-when-to-forget)
- [Condensing with an LLM](#condensing-with-an-llm)
- [How much history to send](#how-much-history-to-send)
- [Ask My Docs v1.10](#ask-my-docs-v110)
- [Hands-on](#hands-on)
- [Exercises](#-exercises-day-18)
- [Recap](#recap)

## What you'll learn today

Until today, every question to Ask My Docs stood alone. Real users don't talk like that. They ask "Can I bring my dog to the office?", and then "How many can come on the same day?" The second question means nothing without the first, and the retriever only sees the second.

1. See **why follow-ups break retrieval**, on a real conversation
2. Build a **conversation eval set**: 8 conversations, 32 turns, each with a hand-written standalone version
3. Compare **five ways to search a follow-up**, from "do nothing" to "ask an LLM to rewrite it"
4. Learn why **topic switches** matter as much as follow-ups
5. Measure how many **tokens of history** each policy adds, and build **Ask My Docs v1.10**, which remembers the conversation

⏱️ Time: about 1.5 hours. No new packages.

## Why follow-ups break retrieval

A RAG system has two readers: the **retriever** and the **LLM**. In a chat, you can give the LLM the whole conversation and it'll understand "they". The retriever can't do that: it turns one piece of text into a vector and a set of keywords, and "How long are they valid?" has neither a topic nor a keyword.

[`1_follow_ups.py`](code/1_follow_ups.py) replays a conversation and shows the section retrieved first, for the message as typed and for its standalone version:

```
👤 Can I bring my dog to the office?   (first)
   as typed:    ✅ zentrova_handbook.md › Office Pets
🤖 Yes, to the Lisbon office on Tuesdays and Thursdays, after registering it with the office manager.

👤 How many can come on the same day?   (follow-up)
   as typed:    ✅ zentrova_handbook.md › Office Pets
   standalone:  ✅ zentrova_handbook.md › Office Pets   "How many dogs may be in the office on the same day?"
🤖 No more than 5 dogs on the same day.

👤 Thanks! Different topic: how do I reset my password?   (switch)
   as typed:    ✅ zentrova_it_help.html › Resetting your password
   standalone:  ✅ zentrova_it_help.html › Resetting your password   "How do I reset my password?"
🤖 Reset it yourself in the self-service portal called Keystone.

👤 How long are they valid?   (follow-up)
   as typed:    ❌ zentrova_handbook.md › Remote Work
   standalone:  ✅ zentrova_it_help.html › Resetting your password   "How long are passwords valid before they expire?"
🤖 Passwords expire every 180 days.
```

The second follow-up was lucky: "on the same day" happens to appear in the Office Pets section. The last one wasn't. "How long are they valid?" lands on Remote Work, and the right answer is never in the context. The LLM then either refuses or, worse, answers from the wrong section.

The fix is to **search for what the user meant, not what they typed**. Everything today is a way of building that standalone question.

## A conversation eval set

To measure the fixes, you need conversations with the right answers. [`data/eval/conversations.jsonl`](../data/eval/conversations.jsonl) has **8 conversations of 4 turns** each. Every turn says what kind of message it is, what was typed, what it means on its own, and where the answer is:

```json
{"conversation": 4, "turn": 4, "type": "follow-up",
 "message": "How long are they valid?",
 "standalone": "How long are passwords valid before they expire?",
 "source": "zentrova_it_help.html", "evidence": "180 days",
 "reply": "Passwords expire every 180 days."}
```

There are three types of message:

| Type | Count | Example |
|------|-------|---------|
| **first** | 8 | "Can I bring my dog to the office?" |
| **follow-up** | 22 | "And in Paris?", "How fast do I have to react to the worst kind?" |
| **switch** | 2 | "Thanks! Different topic: how do I reset my password?" |

The `reply` field plays the assistant's earlier answers when a conversation is replayed, so every strategy sees the same conversation. The `standalone` field is the **upper bound**: what a perfect rewriter would produce.

> ⚠️ This is a small set. One follow-up is about 5 percentage points, and one topic switch is 50. Use it to compare strategies and to find failures to read, not to claim "95%".

## Five ways to search a follow-up

[`conversation.py`](code/ask_my_docs/conversation.py) has five strategies, cheapest first:

| Strategy | What it searches | Cost |
|----------|------------------|------|
| `last` | the message as typed (Ask My Docs until today) | nothing |
| `previous` | the previous user message + this one | nothing |
| `all` | every user message so far | nothing |
| `heuristic` | if this looks like a follow-up, the message that started the topic + this one; on a topic switch, only the new question | nothing |
| `condense` | an LLM rewrites the message as a standalone question | one LLM call per follow-up |

[`2_compare_strategies.py`](code/2_compare_strategies.py) replays all 8 conversations with each strategy and checks the section retrieved first (hit@1), split by message type:

```
8 conversations, 32 messages: 8 first, 22 follow-up, 2 switch

search with                            first (8)  follow-up (22)      switch (2)     all   hit@3
                                           hit@1           hit@1           hit@1   hit@1
last message only                           100%             68%            100%     78%     88%
previous + last message                     100%             91%            100%     94%     97%
whole conversation                          100%             91%             50%     91%     97%
heuristic (follow-up detector)              100%             95%            100%     97%     97%
standalone (hand-written)                   100%            100%            100%    100%    100%
```

<p align="center">
  <img src="images/follow_up_strategies.png" alt="Horizontal bar chart of hit@1 per strategy. Follow-ups: last message 68%, previous + last 91%, whole conversation 91%, heuristic 95%, hand-written standalone 100%. Topic switches: 100% for every strategy except whole conversation, 50%." width="800">
</p>

What the table says:

- **Doing nothing costs a third of the follow-ups.** 68% for follow-ups, against 100% for first messages. Every first message is found, so the retriever is fine. The problem is the missing context.
- **Adding the previous message fixes most of it** (91%) for free. Most follow-ups refer to the turn just before.
- **The heuristic does slightly better** (95%) because it finds the message that *started* the topic, which matters when the conversation goes three turns deep ("And in Paris?" → "Where do I book the hotel then?").
- **Hand-written standalone questions get 100%.** That's the ceiling, and it's what condensing with an LLM tries to reach.

### The follow-up detector

The heuristic needs to guess whether a message is a follow-up. `looks_like_follow_up()` is three cheap rules: the message starts with "and", "but", "what about"…, it contains a referring word ("it", "they", "that", "there", "instead"…), or it has three words or fewer. `strip_switch()` spots topic switches ("Different topic:", "New question:", "Something else"…).

```
The follow-up detector, message by message:
   first      ( 8):  0 detected as follow-up, 0 as topic switch,  8 as standalone
   follow-up  (22): 20 detected as follow-up, 0 as topic switch,  2 as standalone
   switch     ( 2):  0 detected as follow-up, 2 as topic switch,  0 as standalone
```

It missed two follow-ups: "How fast do I have to react to the worst kind?" and "Which servers can I pick?". Neither has a pronoun. They refer back through *meaning* ("the worst kind" of incident, the servers of the VPN), which no word list can catch. Both still found the right section, because their own words were specific enough.

The one follow-up the heuristic got wrong is a different failure:

```
"Where do I book the hotel then?"  ->  searched "How much can I spend on a hotel in London? Where do I book the hotel then?"
```

The detector was right, and adding the anchor was right. But the anchor's words ("spend", "hotel", "London") pulled the search to the **Hotels** section, which has the limits, and not to **Booking Travel**, which says where to book. Concatenating text is a blunt tool: it adds the topic and all of the topic's other words with it.

## Topic switches: knowing when to forget

Look at the **whole conversation** row again: 91% on follow-ups, but **50% on topic switches**. In conversation 4, after two questions about bringing a dog to the office, "Thanks! Different topic: how do I reset my password?" is searched together with dogs and offices, and **Office Pets** comes first, above the password section.

Memory has two jobs, and most tutorials only teach the first:

1. **Remember**, so follow-ups make sense.
2. **Forget**, when the user moves on.

The heuristic handles the second with `strip_switch()`: on a switch it drops the history and searches only the new question, with "Thanks! Different topic:" removed. The `previous` strategy gets switches right by accident: it only looks one message back, so old topics fade quickly. Ask My Docs v1.10 also has `:new` to start over explicitly. Chat apps do the same thing with a "New chat" button.

## Condensing with an LLM

The heuristic can't understand "the worst kind", and it can't rewrite "Where do I book the hotel then?" as "Where do I book hotels for business trips?". An LLM can. This is called **query condensing** (or "question rewriting with history"). It's the standard approach in LangChain, LlamaIndex and most chat-with-your-docs products:

```
You rewrite the user's latest message in a conversation as a standalone question for a search engine.
Rules:
- The question must make sense without the conversation: replace words like "it", "that", "there",
  "the same" or "instead" with what they refer to.
- Keep names, numbers and terms exactly as written.
- If the latest message is already a standalone question, or starts a new topic, return it unchanged,
  without phrases like "thanks" or "different topic".
- Do not answer the question. Do not add facts that aren't in the conversation.
Reply with the question only, on one line.
```

The rules come from the failures above. "Return it unchanged" on a new topic handles switches. "Do not answer" matters because small models often reply "Passwords are valid for 180 days" instead of rewriting, and searching for an *answer* (possibly a wrong one) is worse than searching for the question.

`condense()` never trusts the reply blindly:

- It keeps only the **first line**, and strips "Question:" prefixes and quotes.
- If the result is **empty or longer than 300 characters**, the model rambled, so it **falls back to the heuristic**.
- On the **first message** there's no history, so it makes **no LLM call** at all.

Run it with your model:

```
python 18_Day_Conversational_RAG/code/2_compare_strategies.py --llm
```

It adds a `condense (your model)` row to the table. We don't print one here, because it depends completely on the model. What to look for:

- **Follow-ups: does it beat the heuristic's 95%?** If not, the LLM call isn't paying for itself. A good model should get close to the hand-written 100%.
- **Switches: is it 100%?** A model that drags the old topic into the new question is doing the whole-conversation mistake with extra steps.
- **First messages: still 100%?** A rewriter that "improves" questions that were already fine can break them.
- **Cost**: one extra LLM call before every follow-up, on the critical path. The user waits for it before retrieval even starts. A small, fast model is usually enough for rewriting, even if you answer with a big one.

A common production pattern combines both: **run the heuristic first, and call the LLM only when it says "follow-up"**. First messages and clear switches then cost nothing.

## How much history to send

The retriever gets one standalone question. The LLM that writes the answer also gets the recent conversation, so it can resolve "they" and avoid repeating itself. Ask My Docs v1.10 adds it to the prompt like this:

```
<conversation>
Earlier turns, only to understand the question. Take facts from the context.
User: How do I reset my password?
Assistant: Reset it yourself in the self-service portal called Keystone [1].
</conversation>

<context>
...
```

"Take facts from the context" matters. Earlier answers aren't sources: if one of them was wrong, you don't want the model to repeat it, and you can't cite it.

How much history? [`3_history_budget.py`](code/3_history_budget.py) chains all 32 turns into one long conversation and counts the tokens of the history block for three policies:

```
Tokens of conversation history in the prompt for question n

 question     everything   last 3 turns      last turn
        1              0              0              0
        2             23             23             23
        4             71             71             24
        8            161             66             31
       16            390             85             27
       24            555             69             14
       32            739             71             27
    total         12,067          2,141            739   <- history tokens sent over all 32 questions
```

- **Everything grows without limit.** By question 32 the history alone is 739 tokens, more than twice the Day 15 system prompt (280), and you pay for it on every question. The total over the conversation grows with the square of its length.
- **A window stays flat.** The last 3 turns never go above about 85 tokens.
- These answers are short (one sentence each). With real answers of 100–200 tokens, "everything" reaches thousands of tokens within a few dozen turns. That's why `History` also cuts each earlier answer to 200 characters.

Ask My Docs keeps the **last 3 turns**. Long-running assistants add a **summary** of older turns ("so far the user asked about travel to London and Paris"), which an LLM rewrites every few turns. Day 26 (caching, latency and cost) comes back to this.

## Ask My Docs v1.10

[`4_ask_my_docs.py`](code/4_ask_my_docs.py) now remembers the conversation:

- Every message goes through `search_query()` first (`--memory condense` by default). When the query differs from what you typed, the app shows it as `✏️ standalone`.
- The answer LLM gets the last 3 turns in a `<conversation>` block.
- `:new` starts a new conversation, `:history` shows each turn with what was searched for, and `:memory heuristic` switches strategy while chatting.

With `--memory last` (v1.9's behaviour), the follow-up from the start of today misses:

```
❓ How do I reset my password?
   ...
❓ How long are they valid?
   sources (hybrid + rerank → parents):
  [1] 0.606 ████████████         via child #1  R  -2.39 (was #6)  V #4  B  - zentrova_handbook.md › Remote Work
  [2] 0.592 ████████████         via child #2  R  -3.11 (was #12)  V #7  B  - zentrova_handbook.md › Leave and Holidays
  [3] 0.615 ████████████         via child #3  R  -3.32 (was #5)  V #3  B  - zentrova_travel_policy.pdf › Travel Insurance and Emergencies · p. 3
```

With `--memory heuristic`:

```
❓ How long are they valid?
   ✏️  standalone: How do I reset my password? How long are they valid?
   sources (hybrid + rerank → parents):
  [1] 0.826 █████████████████    via child #1  R   5.81 (was #1)  V #1  B #1 zentrova_it_help.html › Resetting your password
  [2] 0.700 ██████████████       via child #3  R  -1.80 (was #3)  V #3  B #5 zentrova_handbook.md › Security
  [3] 0.570 ███████████          via child #4  R  -7.85 (was #11)  V #7  B  - zentrova_engineering_guide.md › Development Workflow

💬 Passwords expire every 180 days [1].

   ✅ 1 quote found in the sources
   ✅ citations check out
```

*(The sources are real output. The answer is an example; your model's will differ. With `--memory condense`, the standalone line shows your model's rewrite, for example "How long are passwords valid?")*

Note the reranker score: −2.39 for the best section as typed, 5.81 with the topic added. On Day 15 you set a relevance gate at −9. A follow-up that the retriever can't place produces exactly the kind of weak, scattered results that gates and refusals are for. Memory turns a refusal into an answer.

## Hands-on

From the repo root:

1. **Watch follow-ups fail:** `python 18_Day_Conversational_RAG/code/1_follow_ups.py 4`, then try conversations 2, 6 and 8.
2. **Compare strategies:** `python 18_Day_Conversational_RAG/code/2_compare_strategies.py`, then add `--llm` to test condensing with your model.
3. **History budget:** `python 18_Day_Conversational_RAG/code/3_history_budget.py`
4. **Chat:** `python 18_Day_Conversational_RAG/code/4_ask_my_docs.py`. Ask a question, then a follow-up with "it" or "there", then type `:history`. Try a topic switch, then `:new`.

## 💻 Exercises: Day 18

### Level 1

1. Write three follow-ups the detector would miss, like "Which servers can I pick?". What do they have in common?
2. Why does `whole conversation` get follow-ups right as often as `previous`, but fail on topic switches?
3. Why does `condense()` skip the LLM call on the first message? What would go wrong if it didn't?

### Level 2

1. **Grow the eval set.** Add two conversations of five turns about the engineering guide, including a follow-up two turns deep and a topic switch without a "different topic" phrase ("What about expenses?"). How do the strategies do?
2. **Heuristic + LLM.** Add a strategy `hybrid` that calls `condense()` only when `looks_like_follow_up()` is true. Count how many LLM calls it saves on the 32 turns, and compare its hit@1 with `condense`.
3. **Anchor only.** Change the heuristic to search for the anchor message's *nouns* plus the follow-up, instead of the whole anchor. Does it fix "Where do I book the hotel then?" without breaking anything else?

### Level 3

1. **Summarised memory.** Add a `summary` to `History`: every 4 turns, ask the LLM to summarise the conversation so far in two sentences, and send summary + last turn instead of the last 3 turns. Measure the tokens with `3_history_budget.py`, and check that follow-ups still work.
2. **Multi-query for follow-ups.** Combine Day 12 and today: search both the condensed question and the message as typed, and fuse the results with RRF. Does it beat condensing alone? When could searching the typed message help?
3. **Answer with history, judged.** Use the Day 17 faithfulness judge on answers to follow-ups. Does the model ever take a fact from the `<conversation>` block instead of the context? Write a follow-up that tempts it to.

Share your solutions in [`community-solutions/day-18/<your-username>/`](../community-solutions/README.md).

## Recap

- **The retriever can't read the conversation.** Follow-ups like "How long are they valid?" must be turned into **standalone questions** before searching.
- On 32 turns, searching the message as typed found the right section first for only **68% of follow-ups**. Adding the previous message reached 91%, and a cheap **follow-up heuristic** 95%. Hand-written standalone questions set the ceiling at 100%.
- Memory must also **forget**: searching the whole conversation dropped to **50% on topic switches**.
- **Condensing with an LLM** can understand references no word list catches. Validate its output, fall back when it rambles, and skip it when there's no history.
- **Send a window of history** to the answer LLM, not all of it. Over 32 questions, everything costs 12,067 history tokens against 2,141 for the last 3 turns.
- **Ask My Docs v1.10** remembers the conversation, shows its standalone question, and starts over with `:new`.

🎉 **Great job!** Your assistant can hold a conversation now. Tomorrow: **structured outputs and tables**, for questions whose answer is a table, a list or JSON instead of a sentence.

---

<div align="center">

[← Day 17](../17_Day_Evaluating_RAG/README.md) · [🏠 Home](../README.md) · [Day 19 →](../19_Day_Structured_Outputs_and_Tables/README.md)

⭐ If this helped, star the repo so others can find it.

</div>
