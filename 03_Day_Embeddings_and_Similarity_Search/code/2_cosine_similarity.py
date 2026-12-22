"""Step 2: measure meaning with cosine similarity.

Texts with similar meaning get vectors that point in similar directions.
Cosine similarity measures that: close to 1 = very similar, near 0 = unrelated.
"""

import numpy as np

from embeddings import cosine_similarity, embed

# Cosine similarity by hand, on tiny 2-number vectors first:
a, b, c = np.array([1.0, 1.0]), np.array([2.0, 2.1]), np.array([1.0, -1.0])
print("By hand:")
print(f"  a·b / (|a||b|) = {cosine_similarity(a, b):.3f}   (same direction)")
print(f"  a·c / (|a||c|) = {cosine_similarity(a, c):.3f}   (at right angles)\n")

PAIRS = [
    ("Can I bring my kitten?", "Cats are not allowed for allergy reasons."),
    ("Can I bring my dog to work?", "Dogs are welcome in the office on Tuesdays."),
    ("How many vacation days do I get?", "Employees receive 27 days of paid annual leave."),
    ("How many vacation days do I get?", "Passwords must be at least 16 characters long."),
    ("Can I bring my kitten?", "Expenses must be submitted within 47 days."),
]

print("Real sentences:")
for left, right in PAIRS:
    va, vb = embed([left, right])
    score = cosine_similarity(va, vb)
    bar = "█" * round(score * 30)
    print(f"  {score:.3f} {bar}")
    print(f"        {left}  <->  {right}\n")

print("Notice: 'kitten' and 'cats' share no words, but their vectors are close.")
