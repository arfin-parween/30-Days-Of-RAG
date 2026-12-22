"""Step 1: check that your LLM setup works."""

from llm import MODEL, ask

print(f"Model: {MODEL}\n")
print(ask("In one sentence, what is Retrieval-Augmented Generation?"))
