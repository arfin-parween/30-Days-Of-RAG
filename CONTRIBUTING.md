# Contributing to 30 Days of RAG

Thanks for helping. This course is meant to be built by its learners, and every fix, translation and solution makes it better for the next person.

## Ways to contribute

### 1. Share your exercise solutions

Put your solution in its own folder named after your GitHub username:

```
community-solutions/
└── day-01/
    └── your-github-username/
        ├── README.md      # what you did, what you learned (a few lines is fine)
        └── solution.py
```

Rules:
- Only edit files inside your own folder.
- Do not commit API keys or `.env` files.
- Keep it runnable: list any extra packages in your README.

### 2. Translate a day

1. Check [open translation issues](https://github.com/arfin-parween/30-Days-Of-RAG/issues?q=is%3Aissue+label%3Atranslation) so two people don't translate the same day. If there is none, open one with the **Translation** template.
2. Put the translation in `translations/<language-code>/<day-folder>/README.md`, for example `translations/hi/01_Day_Introduction_to_RAG/README.md`. Use [ISO 639-1 codes](https://en.wikipedia.org/wiki/List_of_ISO_639-1_codes).
3. Translate the text, not the code. Code comments may be translated.
4. Link back to the English version at the top.

### 3. Fix something

Typos, broken links, outdated APIs and code that doesn't run are all good pull requests. For small fixes, open the PR directly. For bigger changes (rewriting a section, adding a new topic), open an issue first so we can agree on the approach.

### 4. Add questions to the eval set

The course measures every improvement against [`data/eval/ask_my_docs_eval.jsonl`](data/eval/ask_my_docs_eval.jsonl) (see [Day 6](06_Day_Chunking_and_Evaluation/README.md)). More good questions make every comparison more reliable.

1. Add one line per question: `{"question": "...", "source": "<file in data/>", "evidence": "...", "answer": ["..."]}`.
2. Write the question the way a user would ask it, in your own words. Don't copy the document's wording.
3. The evidence must be copied exactly from the document. Keep it short: just the words that answer the question.
4. `answer` lists short phrases, any of which counts as a correct reply (for example `["15:00", "3 pm"]`).
5. Questions the documents **can't** answer go in [`data/eval/unanswerable.jsonl`](data/eval/unanswerable.jsonl) as `{"question": "..."}`. Check carefully that no document answers them.
6. Run `python 07_Day_Review_Ask_My_Docs_v1/code/2_scorecard.py --retrieval-only`. It refuses to run if any evidence isn't found, so a passing run means your lines are valid.

## Pull request checklist

- [ ] One topic per PR
- [ ] Code runs with the versions in `requirements.txt`
- [ ] No secrets, large binaries or generated files
- [ ] Links checked

## Writing style for lessons

- Short sentences, plain words. Many readers are not native English speakers.
- Explain *why* before *how*.
- Every code block should run as shown.
- Prefer free, local options (Ollama) and keep paid services optional.

## Getting recognized

All contributors are added to the README through the [all-contributors](https://allcontributors.org) bot. After your PR is merged, comment:

```
@all-contributors please add @your-username for content
```

Contribution types: `content`, `translation`, `code`, `bug`, `ideas`, `review`.

## Code of conduct

By taking part you agree to follow our [Code of Conduct](CODE_OF_CONDUCT.md).
