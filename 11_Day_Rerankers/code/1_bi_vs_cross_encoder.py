"""Bi-encoder (embeddings) vs cross-encoder (reranker) on the same chunks.

Run:  python 1_bi_vs_cross_encoder.py
"""

import time

from ask_my_docs import config
from ask_my_docs.chunkers import chunk_all
from ask_my_docs.embeddings import embed, normalize
from ask_my_docs.loaders import load_folder
from ask_my_docs.rerank import cross_encoder, rerank_scores

chunks = chunk_all(load_folder(config.DATA_DIR), config.CHUNKER)
by_label = {c.label(): c for c in chunks}
question = "Is there a day with no meetings?"
picked = [by_label[label] for label in (
    "zentrova_handbook.md › Introduction",        # has "Quiet Friday: no meetings may be scheduled"
    "zentrova_handbook.md › Leave and Holidays",
    "zentrova_engineering_guide.md › On-call",
)]

print(f"Q: {question}\n")
print(f"   {'bi-encoder':>10} {'cross-encoder':>14}  chunk")
q_vec = normalize(embed([question]))[0]
cosines = normalize(embed([c.text for c in picked])) @ q_vec
for chunk, cosine, score in zip(picked, cosines, rerank_scores(question, [c.text for c in picked])):
    print(f"   {cosine:>10.3f} {score:>14.2f}  {chunk.label()}")
print(f"\n   The bi-encoder's scores are all between {min(cosines):.2f} and {max(cosines):.2f}, "
      "and the right chunk isn't the highest.\n   The cross-encoder's scores are logits: only the order matters, and it's right.")

print(f"\nThe cost, for {len(chunks)} chunks:")
embed(["warm-up"]), cross_encoder()  # load both models first
start = time.perf_counter()
embed([c.text for c in chunks])
index_s = time.perf_counter() - start
start = time.perf_counter()
embed([question])
query_ms = (time.perf_counter() - start) * 1000
start = time.perf_counter()
rerank_scores(question, [c.text for c in chunks])
rerank_ms = (time.perf_counter() - start) * 1000
print(f"   bi-encoder:    embed all chunks once {index_s:.1f} s, then {query_ms:.0f} ms per question")
print(f"   cross-encoder: nothing to prepare, but {rerank_ms:.0f} ms per question to score all {len(chunks)} chunks")
print(f"   With 1 million chunks the cross-encoder would need about "
      f"{rerank_ms / len(chunks) * 1_000_000 / 1000 / 3600:.0f} hours per question. Hence: rerank a short list only.")
