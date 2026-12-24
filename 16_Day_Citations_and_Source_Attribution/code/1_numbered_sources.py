"""What the LLM sees when it's asked to cite: numbered sources.

Since Day 5 every chunk has carried a label (file › section · page). For
citations, the context also gives each source a short number the model can
write after a sentence. This script shows the context for one question, and
what numbering and the citation rules cost in tokens.

Run:  python 1_numbered_sources.py
      python 1_numbered_sources.py "your question"

No LLM needed.
"""

import sys

import tiktoken

from ask_my_docs import config
from ask_my_docs.hybrid import HybridStore
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import CURRENT_ONLY, attach_catalog
from ask_my_docs.parents import ParentStore
from ask_my_docs.prompt import PROMPTS, build_context
from ask_my_docs.rerank import RerankStore
from ask_my_docs.vectorstore import ChromaStore

question = sys.argv[1] if len(sys.argv) > 1 else "Do I need the VPN at a hotel, and what is the hotel limit in Berlin?"
documents = attach_catalog(load_folder(config.DATA_DIR))
index = ParentStore(RerankStore(HybridStore(ChromaStore("children-200-contextual-of-sections", name="data"))))
index.sync(documents, quiet=True)
hits = index.search(question, config.TOP_K, where=CURRENT_ONLY)

print(f"Q: {question}\n\nThe context, as prompt v3 sees it (each source cut to 3 lines here):\n")
for block in build_context(hits, numbered=True).split("\n\n"):
    lines = block.splitlines()
    print("   " + "\n   ".join(lines[:3]) + ("\n   …" if len(lines) > 3 else ""))
    print()

tokens = tiktoken.get_encoding("cl100k_base")
count = lambda text: len(tokens.encode(text))  # noqa: E731
print("What citations cost, in tokens (cl100k_base):")
print(f"   context with labels only (v0-v2)   {count(build_context(hits)):>5}")
print(f"   context with numbered labels (v3)  {count(build_context(hits, numbered=True)):>5}")
print(f"   system prompt v2                   {count(PROMPTS['v2']):>5}")
print(f"   system prompt v3                   {count(PROMPTS['v3']):>5}")

print("\nWhat a citation points to: a file, a section, and for PDFs a page")
for n, (chunk, _) in enumerate(hits, start=1):
    print(f"   [{n}] {chunk.label()}")
