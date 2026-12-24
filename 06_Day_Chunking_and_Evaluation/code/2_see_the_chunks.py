"""See where each chunker cuts the same document.

Run:  python 2_see_the_chunks.py                                (the travel policy PDF)
      python 2_see_the_chunks.py data/zentrova_engineering_guide.md
"""

import re
import sys
from pathlib import Path

from chunkers import CHUNKERS
from embeddings import REPO_ROOT
from loaders import load_file

path = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "data" / "zentrova_travel_policy.pdf"
doc = load_file(path)
fact = "In Berlin, London and Lisbon the limit is 190 euros per night"


def one_line(text: str) -> str:
    return re.sub(r"\s+", " ", text)


for name, chunker in CHUNKERS.items():
    chunks = chunker(doc)
    print(f"\n=== {name}: {len(chunks)} chunks ===")
    for chunk in chunks:
        text = one_line(chunk.text)
        start, end = text[:38], text[-38:]
        print(f"  [{len(chunk.text):>4} chars] «{start}» … «{end}»")

    if fact.lower() in one_line(doc.text).lower():
        whole = any(fact.lower() in one_line(c.text).lower() for c in chunks)
        print(f"  The Berlin hotel rule is {'✅ whole in one chunk' if whole else '❌ cut in two'}")
