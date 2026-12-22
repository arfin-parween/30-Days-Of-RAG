"""Step 3: give the model the document and ask again.

We paste the *whole* handbook into the prompt. This works for one short file,
but it will not scale to 10,000 pages. Fixing that is what retrieval is for.
"""

from llm import REPO_ROOT, ask

handbook = (REPO_ROOT / "data" / "zentrova_handbook.md").read_text(encoding="utf-8")

QUESTIONS = [
    "At Zentrova Labs, how many days per year can I work from another country?",
    "What is the yearly learning budget at Zentrova Labs?",
    "Can I bring my cat to the Zentrova Labs office?",
]

SYSTEM = (
    "Answer using only the context provided. "
    "If the answer is not in the context, say you don't know."
)

for question in QUESTIONS:
    prompt = f"Context:\n{handbook}\n\nQuestion: {question}"
    print(f"Q: {question}")
    print(f"A: {ask(prompt, system=SYSTEM)}\n")

print(f"(The prompt carried the full handbook: {len(handbook):,} characters every time.)")
