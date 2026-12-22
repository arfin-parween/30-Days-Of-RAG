"""Step 2: ask about private data the model has never seen.

Zentrova Labs is fictional, so the model cannot know these answers.
Watch what it does: does it admit it doesn't know, or does it make something up?
"""

from llm import ask

QUESTIONS = [
    "At Zentrova Labs, how many days per year can I work from another country?",
    "What is the yearly learning budget at Zentrova Labs?",
    "Can I bring my cat to the Zentrova Labs office?",
]

for question in QUESTIONS:
    print(f"Q: {question}")
    print(f"A: {ask(question)}\n")
