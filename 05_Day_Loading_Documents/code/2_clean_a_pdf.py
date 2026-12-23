"""See why raw PDF text hurts RAG, and what cleaning fixes.

Run:  python 2_clean_a_pdf.py
      python 2_clean_a_pdf.py path/to/your.pdf
"""

import sys
from pathlib import Path

from cleaning import remove_repeated_lines
from embeddings import REPO_ROOT
from index import build_index, search, split_document
from loaders import load_pdf
from pypdf import PdfReader

path = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "data" / "zentrova_travel_policy.pdf"

# 1. What pypdf gives you on page 2, before any cleaning.
raw_pages = [page.extract_text() or "" for page in PdfReader(path).pages]
print(f"=== Raw text of page 2 of {path.name} ===")
print(raw_pages[1] if len(raw_pages) > 1 else raw_pages[0])

# 2. The headers and footers we detect, because they repeat on every page.
_, repeated = remove_repeated_lines(raw_pages)
print("\n=== Lines repeated on most pages (removed) ===")
for line in sorted(repeated):
    print("  ✂", line)

# 3. Chunks before and after cleaning.
raw, clean = load_pdf(path, clean=False), load_pdf(path, clean=True)
for name, doc in [("raw", raw), ("clean", clean)]:
    chunks = split_document(doc)
    print(f"\n=== Chunks from the {name} text: {len(chunks)} ===")
    for chunk in chunks:
        print(f"  {chunk.label()}  ({len(chunk.text)} chars)")

# 4. The same question against both indexes. (The right answer is 165 euros:
#    Paris is not one of the three cities with the higher limit.)
question = "What is the hotel limit in Paris?"
print(f"\n=== Q: {question} ===")
for name, doc in [("raw", raw), ("clean", clean)]:
    chunks, matrix = build_index([doc], name=f"day05-{name}")
    (best, score), *_ = search(question, chunks, matrix, k=1)
    print(f"\n[{name}] top chunk: {best.label()}  score {score:.3f}")
    print("   " + best.text.replace("\n", "\n   "))
