"""Load every document in data/ and look at what the loaders give back.

Run:  python 1_load_everything.py              (the course's data/ folder)
      python 1_load_everything.py my_folder/   (your own files)
"""

import sys
from pathlib import Path

import tiktoken

from embeddings import REPO_ROOT
from loaders import load_path

encoder = tiktoken.get_encoding("o200k_base")
path = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "data"

documents = load_path(path)
print(f"Loaded {len(documents)} documents from {path.name}/\n")

print(f"{'source':<30} {'type':<5} {'chars':>6} {'tokens':>7}  title")
print("-" * 78)
for doc in documents:
    m = doc.metadata
    print(f"{m['source']:<30} {m['type']:<5} {len(doc.text):>6} {len(encoder.encode(doc.text)):>7}  {m['title']}")

# Every Document looks the same from here on, whatever file it came from.
for doc in documents:
    print(f"\n=== {doc.metadata['source']} ===")
    print({k: v for k, v in doc.metadata.items() if k != "page_starts"})
    preview = doc.text[:260].rstrip()
    print(preview + (" ..." if len(doc.text) > 260 else ""))
