"""BM25, step by step, on the question embeddings got wrong since Day 4.

Run:  python 1_bm25_by_hand.py
"""

from ask_my_docs import config
from ask_my_docs.bm25 import BM25, tokenize
from ask_my_docs.chunkers import chunk_all
from ask_my_docs.loaders import load_folder
from ask_my_docs.vectorstore import ChromaStore

documents = load_folder(config.DATA_DIR)
chunks = chunk_all(documents, config.CHUNKER)
bm25 = BM25(chunks)

print("1. Tokenize: lowercase words, without stopwords")
for text in ("Is there a day with no meetings?", "What is itdesk@zentrova.example for?"):
    print(f"   {text!r:<42} -> {tokenize(text)}")

print(f"\n2. IDF: rare words count more ({len(chunks)} chunks)")
for word in ("zentrova", "euros", "day", "no", "meetings", "toggler"):
    n = sum(word in d for d in bm25.docs)
    print(f"   {word:<10} in {n:>2} chunks   idf {bm25.idf.get(word, 0):.2f}")

question = "Is there a day with no meetings?"
words = tokenize(question)
print(f"\n3. BM25 top 3 for {question!r}, and what each word added")
scores = bm25.score(question)
for i in sorted(range(len(chunks)), key=lambda i: -scores[i])[:3]:
    parts = [f"{w} {bm25.score(w)[i]:.2f}" for w in words if bm25.score(w)[i]]  # one word at a time
    print(f"   {scores[i]:5.2f}  {chunks[i].label():<42} ({' + '.join(parts)})")

store = ChromaStore(name="data-day10")
store.sync(documents, quiet=True)
print("\n4. Vector search top 3 for the same question")
for chunk, score in store.search(question, 3):
    print(f"   {score:.3f}  {chunk.label()}")
