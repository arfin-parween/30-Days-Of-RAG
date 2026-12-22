"""Step 3: needle in a haystack.

We hide one fact (the needle) inside a pile of filler text (the haystack),
then ask the model to find it. We vary the haystack size and where the needle
sits. Watch when the model starts missing it.

Run:  python 3_needle_in_haystack.py            (default sizes)
      python 3_needle_in_haystack.py 500 4000   (custom sizes, in tokens)
"""

import random
import sys

import tiktoken

from llm import MODEL, ask

enc = tiktoken.get_encoding("o200k_base")

NEEDLE = "The Wi-Fi password for the Zentrova rooftop terrace is purple-otter-58."
QUESTION = "What is the Wi-Fi password for the Zentrova rooftop terrace?"
SECRET = "purple-otter-58"

TEAMS = ["Lisbon", "Berlin", "Nairobi", "Pune", "Toronto", "Osaka"]
THINGS = ["chairs", "monitors", "plants", "whiteboards", "lamps", "standing desks"]
MONTHS = ["January", "March", "May", "July", "September", "November"]


def filler_sentence(rng: random.Random) -> str:
    return (
        f"The {rng.choice(TEAMS)} team ordered {rng.randint(2, 40)} "
        f"{rng.choice(THINGS)} in {rng.choice(MONTHS)}."
    )


def build_haystack(target_tokens: int, position: float, seed: int = 42) -> str:
    """Filler of roughly target_tokens, with the needle at `position` (0=start, 1=end)."""
    rng = random.Random(seed)
    sentences, tokens = [], 0
    while tokens < target_tokens:
        sentence = filler_sentence(rng)
        sentences.append(sentence)
        tokens += len(enc.encode(" " + sentence))
    sentences.insert(int(position * len(sentences)), NEEDLE)
    return " ".join(sentences)


def main() -> None:
    sizes = [int(s) for s in sys.argv[1:]] or [500, 2_000, 8_000]
    positions = {"start": 0.0, "middle": 0.5, "end": 1.0}

    print(f"Model: {MODEL}\n")
    print(f"{'haystack':>10} | {'needle at':>9} | found?")
    print("-" * 32)
    for size in sizes:
        for name, pos in positions.items():
            haystack = build_haystack(size, pos)
            prompt = f"Text:\n{haystack}\n\nQuestion: {QUESTION}\nAnswer briefly."
            answer = ask(prompt)
            found = "✅" if SECRET in answer.lower() else f"❌  ({answer[:40]!r})"
            print(f"{size:>7,} tk | {name:>9} | {found}")
    print("\nFailures on large haystacks? Your prompt may be bigger than the model's")
    print("context window. See 'The Ollama gotcha' in today's README.")


if __name__ == "__main__":
    main()
