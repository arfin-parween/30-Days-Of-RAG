"""Step 1: see what tokens look like.

LLMs don't read characters or words. They read tokens: chunks of text from a
fixed vocabulary. This script uses tiktoken (OpenAI's tokenizer) to show how
text is split. Other models use other tokenizers, so their counts differ a
little, but the idea is the same.
"""

import tiktoken

enc = tiktoken.get_encoding("o200k_base")

SAMPLES = [
    "Hello world!",
    "Retrieval-Augmented Generation",
    "unbelievably",
    "Zentrova Labs pays a home office allowance of 640 euros.",
    "कर्मचारियों को 27 दिन की छुट्टी मिलती है।",  # Hindi: "Employees get 27 days of leave."
]

for text in SAMPLES:
    ids = enc.encode(text)
    pieces = [enc.decode([i]) for i in ids]
    print(f"{text!r}")
    print(f"  {len(text)} characters, {len(text.split())} words, {len(ids)} tokens")
    print(f"  pieces: {pieces}\n")
