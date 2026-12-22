"""Step 2: think in token budgets.

How big is our handbook in tokens? How many copies would fit in different
context windows? And does our estimate match what the provider reports?
"""

import tiktoken

from llm import MODEL, REPO_ROOT, ask_with_usage

enc = tiktoken.get_encoding("o200k_base")
handbook = (REPO_ROOT / "data" / "zentrova_handbook.md").read_text(encoding="utf-8")
handbook_tokens = len(enc.encode(handbook))

print(f"Handbook: {len(handbook):,} characters ≈ {handbook_tokens:,} tokens")
print(f"Rule of thumb for English: 1 token ≈ {len(handbook) / handbook_tokens:.1f} characters\n")

# The answer shares the window with the prompt, so keep room for it.
ANSWER_RESERVE = 1_000

print("How many handbooks fit in one prompt?")
for window in [4_096, 8_192, 128_000, 1_000_000]:
    fits = (window - ANSWER_RESERVE) // handbook_tokens
    print(f"  {window:>9,}-token window -> {fits:>5,} handbooks")

# A real company has thousands of documents. Say 5,000 pages of ~500 tokens each:
company_tokens = 5_000 * 500
print(f"\nA 5,000-page company wiki ≈ {company_tokens:,} tokens. That fits in none of them.")

# Compare our estimate with what the provider counts.
question = "How many days of annual leave do I get?"
prompt = f"Context:\n{handbook}\n\nQuestion: {question}"
answer, usage = ask_with_usage(prompt)

print(f"\nAsked {MODEL}: {question}")
print(f"  tiktoken estimate of prompt: {len(enc.encode(prompt)):,} tokens")
if usage:
    print(f"  provider reports:            {usage['prompt_tokens']:,} prompt tokens, "
          f"{usage['completion_tokens']:,} answer tokens")
else:
    print("  (this provider did not report token usage)")
print(f"  answer: {answer}")
