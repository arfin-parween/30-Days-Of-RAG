<div align="center">

# 30 Days of RAG: Day 9 · Metadata and Filtering

[← Day 8](../08_Day_Vector_Databases/README.md) · [🏠 Home](../README.md) · [Day 10 →](../10_Day_Hybrid_Search/README.md)

</div>

---

## 📔 Day 9

- [What you'll learn today](#what-youll-learn-today)
- [Metadata on every chunk](#metadata-on-every-chunk)
- [Old versions poison retrieval](#old-versions-poison-retrieval)
- [Writing filters](#writing-filters)
- [Filters from the question](#filters-from-the-question)
- [Filter before the search, not after](#filter-before-the-search-not-after)
- [When filters hurt](#when-filters-hurt)
- [Ask My Docs v1.2](#ask-my-docs-v12)
- [Hands-on](#hands-on)
- [Exercises](#-exercises-day-9)
- [Recap](#recap)

## What you'll learn today

Since yesterday, every chunk in the vector database carries metadata. Today you'll put it to work:

1. Give every chunk a **department, status and date**, from a small catalog file
2. Add an **old version** of the travel policy and watch it slip out-of-date facts into the context
3. Fix it with one **metadata filter**, and write your own filters
4. Read filters from the question itself, with **rules** and with the LLM (**self-query**)
5. Measure why vector databases filter **before** the search, not after
6. Build **Ask My Docs v1.2** with filters

⏱️ Time: about 1.5 hours. No new packages.

## Metadata on every chunk

Metadata is everything you know about a chunk apart from its text: where it came from, who owns it, when it was written. The loaders already give us `source` and `type`. Real companies know more, usually in a document management system. Ours is a JSON file, [`data/metadata/catalog.json`](../data/metadata/catalog.json):

```json
"zentrova_travel_policy.pdf":     {"department": "finance", "status": "current",  "updated": "2026-01-15"},
"zentrova_travel_policy_2024.md": {"department": "finance", "status": "archived", "updated": "2024-03-01"}
```

`attach_catalog()` in [`metadata.py`](code/ask_my_docs/metadata.py) copies each entry onto its document, and the chunker copies the document's metadata onto every chunk. [`1_metadata_tour.py`](code/1_metadata_tour.py) shows the result:

```
1. Document metadata (from the loader + data/metadata/catalog.json)

   source                           type  department   status    updated
   zentrova_engineering_guide.md    md    engineering  current   20261005
   zentrova_handbook.md             md    people       current   20260901
   zentrova_it_help.html            html  it           current   20261120
   zentrova_travel_policy.pdf       pdf   finance      current   20260115

2. Every chunk carries its document's metadata:
   zentrova_engineering_guide.md › On-call
   {'status': 'current', 'department': 'engineering', 'updated': 20261005, 'type': 'md'}
```

Notice that the dates became numbers: `2026-10-05` is stored as `20261005`. Chroma (like many vector databases) can only compare **numbers** with `>` and `<`, and a date written as YYYYMMDD sorts correctly as a number.

> 💡 Metadata is part of the chunk id since today (`vectorstore.py`). When you mark a document as archived, its chunks get new ids, and `sync()` replaces them. Otherwise the database would keep the old `status: current` forever.

## Old versions poison retrieval

Every company has old versions of documents lying around. We added one: [`data/archive/zentrova_travel_policy_2024.md`](../data/archive/zentrova_travel_policy_2024.md), the travel policy from 2024. It looks almost the same as the current one, but most facts have changed: hotels were 160 euros in London (now 190), the emergency number was different, a director approved trips (now a Vice President).

[`2_conflicting_versions.py`](code/2_conflicting_versions.py) puts both versions in the index:

```
   Q: How much can I spend on a hotel in London?
     0.799  zentrova_travel_policy_2024.md › Hotels                 ARCHIVED
     0.797  zentrova_travel_policy.pdf › Hotels · p. 1-2
     0.656  zentrova_travel_policy.pdf › Daily Allowance · p. 2

   Q: What number do I call if something goes wrong abroad?
     0.746  zentrova_travel_policy.pdf › Travel Insurance and Emergencies · p. 3
     0.696  zentrova_travel_policy_2024.md › Travel Insurance and Emergencies ARCHIVED
     0.598  zentrova_engineering_guide.md › On-call
```

For London, the **old** chunk wins by 0.002. Of course it does: both chunks are about hotels in London, and an embedding has no idea which one is current. The LLM now gets "160 euros" and "190 euros" in the same context and has to guess. A typical answer:

> 💬 The hotel limit in London is 160 euros per night [zentrova_travel_policy_2024.md › Hotels].
>
> *(Example only. Your model may pick either number, or mention both.)*

The fix is one filter: `where={"status": {"$ne": "archived"}}`. Across all 7 travel questions:

```
2. All 7 travel questions: how often is an archived chunk in the top 3?
   no filter            archived chunk in top 3: 4/7   ranked #1: 1/7
   status != archived   archived chunk in top 3: 0/7   ranked #1: 0/7

3. The whole eval set (33 questions), archive in the index
                         hit@1  hit@3    MRR
   no filter               76%    97%   0.86
   status != archived      79%    97%   0.88
```

Look at hit@3: **97% either way**. The right chunk is still in the top 3, so the scorecard barely notices the problem. But 4 of the 7 travel questions also hand the LLM an out-of-date fact. Hit rate measures "is the right chunk there?", not "is a wrong chunk there too?". Keep that blind spot in mind; Week 3 adds metrics for it.

> 💡 Deleting old documents would also work, but companies often have to keep them (audits, "what was the policy when I travelled?"). Marking them as archived and filtering is the usual answer.

## Writing filters

A Chroma filter is a dictionary, called `where`:

| Filter | Meaning |
|--------|---------|
| `{"department": "it"}` | department is "it" (short for `{"$eq": "it"}`) |
| `{"status": {"$ne": "archived"}}` | anything but archived |
| `{"updated": {"$gte": 20261001}}` | updated on or after 1 October 2026 (also `$gt`, `$lt`, `$lte`) |
| `{"department": {"$in": ["it", "engineering"]}}` | one of several values (and `$nin`: none of them) |
| `{"$and": [filter1, filter2]}` | both must match (also `$or`) |

Typing dictionaries is tedious, so `parse_filter()` reads a short text version, which Ask My Docs uses too:

```python
parse_filter("department=it, updated>=20261001")
# {'$and': [{'department': {'$eq': 'it'}}, {'updated': {'$gte': 20261001}}]}
```

Here is one question with four different filters (from `1_metadata_tour.py`):

```
3. Q: What do I need to do before I can start working here?

   filter: (none)
     0.613  zentrova_handbook.md › Remote Work  [people, 20260901]
     0.535  zentrova_engineering_guide.md › On-call  [engineering, 20261005]
     0.532  zentrova_handbook.md › Security  [people, 20260901]

   filter: department=engineering
     0.535  zentrova_engineering_guide.md › On-call  [engineering, 20261005]
     0.497  zentrova_engineering_guide.md › Development Workflow  [engineering, 20261005]
     0.478  zentrova_engineering_guide.md › Architecture  [engineering, 20261005]

   filter: updated>=20261001
     0.535  zentrova_engineering_guide.md › On-call  [engineering, 20261005]
     0.529  zentrova_it_help.html › Printing  [it, 20261120]
     0.519  zentrova_it_help.html › Connecting to the VPN  [it, 20261120]
```

A filter doesn't make a chunk more relevant. It removes candidates, and search ranks whatever is left. With `updated>=20261001`, "Printing" is the second-best answer to a question about starting a job, simply because the handbook was filtered out.

## Filters from the question

Users don't type `department=finance`. They say "according to the travel policy". [`3_filters_from_the_question.py`](code/3_filters_from_the_question.py) tries two ways to spot that.

**1. Rules.** A few regular expressions in `QUESTION_RULES`, such as `travel policy` → `department=finance`. Free, instant and predictable:

```
Q: According to the travel policy, how much is the daily allowance?
   rules:      {'department': 'finance'}   (matched 'travel policy')
   top hit, no filter:   0.850  zentrova_travel_policy.pdf › Daily Allowance · p. 2
   top hit, rule filter: 0.850  zentrova_travel_policy.pdf › Daily Allowance · p. 2

Q: What is the hotel limit in Paris?
   rules:      None

Q: Does the handbook mention the travel policy?
   rules:      {'department': 'finance'}   (matched 'travel policy')
   top hit, no filter:   0.668  zentrova_handbook.md › Expenses
   top hit, rule filter: 0.664  zentrova_travel_policy.pdf › Approvals · p. 2
```

Two lessons. First, with only four documents, naming the document rarely changes the top hit: the embedding already picks up "travel policy". Filters from the question start to pay off with hundreds of similar documents. Second, rules are brittle: the last question is **about the handbook**, but the rule saw "travel policy" and filtered the handbook away.

**2. Self-query.** Ask the LLM to write the filter. `self_query()` sends a short prompt listing the departments and asks for JSON:

```
Q: Does the handbook mention the travel policy?
   self-query: {'department': 'people'}   (LLM said: '{"department": "people"}')
```

*(Example only. Run `python 3_filters_from_the_question.py --llm` to see what your model says.)*

An LLM understands "is this question about the handbook?" much better than a regex. It also costs an extra LLM call before every search, and it can reply with anything: broken JSON, a department that doesn't exist, a polite paragraph. So `self_query()` **checks the reply** and searches without a filter when it's not valid. Never pass LLM output straight into a database query.

## Filter before the search, not after

There are two ways to combine a filter with vector search:

<p align="center">
  <img src="images/pre_vs_post_filtering.svg" alt="Two flows for the question 'How often do I have to change my password?' with the filter department = it. Post-filter: take the top 3 of all 34 chunks, then throw away the two handbook chunks, so only 1 chunk reaches the LLM. Pre-filter: keep the 4 IT chunks first, then take the top 3 of those, so 3 chunks reach the LLM." width="100%">
</p>

[`4_pre_vs_post_filtering.py`](code/4_pre_vs_post_filtering.py) gives every eval question a **correct** filter (its own document's department) and counts what each method returns:

```
33 questions, each filtered to its own department. k = 3.

method                             avg results  fewer than k   none  hit@3
--------------------------------------------------------------------------
post-filter (top 3, then filter)           2.1            22      0    97%
post-filter (top 12, then filter)          2.9             2      0    97%
pre-filter (Chroma where)                  3.0             0      0    97%
```

Post-filtering returned fewer than 3 chunks for **22 of 33 questions**, even though every filter was right. Fetching 4 times more and then filtering helps, but you never know how many to fetch: with a strict filter on a large collection, the top 100 might contain no match at all.

Pre-filtering always fills all k slots, because it only searches among chunks that match. That's why vector databases implement filtering inside the index, and why `where` belongs in the query rather than in a Python loop afterwards. (Here hit@3 is the same for all three, because our collection is tiny and the right chunk is usually the top hit anyway. With a large collection, post-filtering also starts losing the right chunk.)

## When filters hurt

A filter is a hard rule. If it's wrong, the right chunk **can't** be found, however good your embeddings are:

- **Wrong filter from the question:** the handbook example above.
- **Missing metadata:** a document without a `department` never matches `department=it`. Our catalog has an entry for every course file; your own files get only `source`, `type` and `status: current`.
- **Too strict:** `updated>=20261101` on a question about hotels returns IT chunks only, and the LLM answers from those (or, better, refuses).

Rules of thumb:

1. Use filters for things that are **true or false**, like "archived", "this user may see it" or "this customer's data". These are not a matter of similarity.
2. Be careful with filters **guessed** from the question. Show the user which filter was applied, so they can notice when it's wrong.
3. When a guessed filter returns weak results, search again without it.

> 💡 The most important filter in a real product is **access control**: `where={"team": {"$in": user.teams}}`, so people only retrieve documents they're allowed to read. If that filter is missing, your RAG app leaks documents. Day 28 covers this.

## Ask My Docs v1.2

[`5_ask_my_docs.py`](code/5_ask_my_docs.py) adds filters, and [`metadata.py`](code/ask_my_docs/metadata.py) is the new module in the package:

| Feature | How |
|---------|-----|
| Archived documents never searched | `status != archived` is added to every query (switch off with `--all-versions`) |
| A fixed filter | `--where "department=it"` at startup, or `:filter department=it` while chatting |
| Filters from the question | the rules above; shown as `🔎 filter ...` so you can see them (switch off with `--no-auto-filter`) |
| See the metadata | `:docs` lists every document with department, status and date |
| Old versions | `--archive` also loads `data/archive/` (filtered out, unless `--all-versions`) |

```
python 09_Day_Metadata_and_Filtering/code/5_ask_my_docs.py --archive
```

```
📚 Ask My Docs v1.2 · data · recursive-500 · k=3 · llama3.2
Loaded 5 documents
Synced 37 chunks: 37 added, 0 removed, 0 unchanged (5.3s)
Filter: {'status': {'$ne': 'archived'}}
Type a question, or :quit to exit.

❓ How much can I spend on a hotel in London?
   sources:
     0.797 ████████████████     zentrova_travel_policy.pdf › Hotels · p. 1-2
     0.656 █████████████        zentrova_travel_policy.pdf › Daily Allowance · p. 2
     0.622 ████████████         zentrova_handbook.md › Expenses

💬 In London, hotels are reimbursed up to 190 euros per night [zentrova_travel_policy.pdf › Hotels · p. 1-2].

❓ What does the travel policy say about trains?
   🔎 filter {'department': 'finance'} (you said 'travel policy')
   sources:
     0.730 ███████████████      zentrova_travel_policy.pdf › Flights and Trains · p. 1
     0.681 ██████████████       zentrova_travel_policy.pdf › Introduction · p. 1
     0.633 █████████████        zentrova_travel_policy.pdf › Approvals · p. 2

❓ :filter department=it
   filter: {'$and': [{'status': {'$ne': 'archived'}}, {'department': {'$eq': 'it'}}]}
```

*(The sources and filters are real output. The answer is an example; your model's wording will differ.)*

The archive is loaded, but the old London chunk never shows up. Run the same thing with `--all-versions` and it's back at the top, at 0.799.

## Hands-on

From the repo root:

1. **Tour:** `python 09_Day_Metadata_and_Filtering/code/1_metadata_tour.py`
2. **Old versions:** `python 09_Day_Metadata_and_Filtering/code/2_conflicting_versions.py`
3. **Filters from the question:** `python 09_Day_Metadata_and_Filtering/code/3_filters_from_the_question.py`, then again with `--llm`
4. **Pre vs post:** `python 09_Day_Metadata_and_Filtering/code/4_pre_vs_post_filtering.py`
5. **Chat:** `python 09_Day_Metadata_and_Filtering/code/5_ask_my_docs.py --archive`, then ask about London hotels, and again with `--all-versions`. Try `:docs`, `:filter updated>=20261001` and `:filter off`.

## 💻 Exercises: Day 9

### Level 1

1. In `data/metadata/catalog.json`, change the IT help page's status to `archived`. Run `5_ask_my_docs.py` and ask how long a password must be. What happens, and how many chunks did `sync` replace?
2. Write a filter for "documents from finance or people, updated in 2026". Test it with `:filter` (hint: `parse_filter` can't do `$in`, so try it in Python).
3. Why are dates stored as `20260115` and not as `"2026-01-15"`?

### Level 2

1. **More rules.** Add rules to `QUESTION_RULES` for "expenses", "VPN" and "on-call". Then measure on the eval set: for how many questions does a rule fire, and does hit@1 go up or down?
2. **Fallback.** Change `5_ask_my_docs.py` so that when an automatic filter gives a best score below 0.5, it searches again without the filter and says so.
3. **Newest wins.** Instead of filtering the archive out, keep it and put each chunk's `updated` date in the context, then tell the LLM in the prompt to prefer the newest source. Does your model answer the London question correctly?

### Level 3

1. **Self-query, measured.** Write 15 questions, some naming a document and some not, with the correct filter for each. Compare rules and `self_query()` on how often they produce the right filter. Count the LLM's invalid replies too.
2. **Access control.** Add a `team` field to the catalog and a `--user` option that only allows the teams a user belongs to. Write a test that proves a user can never retrieve a chunk from another team, even with `:filter off`.
3. **Large-scale post-filtering.** Using the synthetic data from Day 8, put 100,000 vectors in 50 "departments" and measure post-filtering with top 10, 100 and 1,000 against pre-filtering. How often does post-filtering return nothing?

Share your solutions in [`community-solutions/day-09/<your-username>/`](../community-solutions/README.md).

## Recap

- **Metadata** (source, department, status, date) travels with every chunk, and the vector database can filter on it.
- Old versions of documents look just as relevant as new ones. Embeddings can't tell them apart, so mark them as **archived** and filter them out.
- **Hit rate doesn't see wrong extra chunks**: it stayed at 97% while 4 of 7 travel questions sent outdated facts to the LLM.
- Filters can come from the user, from **rules** or from the LLM (**self-query**). Always check a filter the LLM wrote, and show users which filter was applied.
- **Pre-filter, don't post-filter**: post-filtering returned fewer than 3 chunks for 22 of 33 questions, even with correct filters.
- A wrong filter makes the right answer impossible to find. Filter on facts that are true or false (status, permissions); be careful with guesses.

🎉 **Well done!** Ask My Docs can now ignore old versions and search where you tell it to. Tomorrow you'll fix a weakness of embeddings that no filter can fix: exact words like product codes and names. Welcome to **hybrid search**.

---

<div align="center">

[← Day 8](../08_Day_Vector_Databases/README.md) · [🏠 Home](../README.md) · [Day 10 →](../10_Day_Hybrid_Search/README.md)

⭐ If this helped, star the repo so others can find it.

</div>
