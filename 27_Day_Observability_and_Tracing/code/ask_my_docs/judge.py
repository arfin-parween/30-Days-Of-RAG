"""LLM-as-judge: an LLM grades the answers of another LLM (Day 17).

Two judges, for the two questions string checks can't answer:

    correctness   does the ANSWER say the same as a REFERENCE answer?   (needs a reference)
    faithfulness  is every claim in the ANSWER stated in the CONTEXT?   (needs no reference)

Both reply in JSON, give their reason BEFORE their verdict (so the verdict
follows from the reasoning, not the other way round), and run at
temperature 0. Faithfulness is recomputed from the per-claim verdicts: we
don't trust the model to add up its own list.

A judge is a model too, so it makes mistakes. Measure it against human
labels before you trust it: see 2_llm_judge.py.
"""

import json
import re
from dataclasses import dataclass, field

from .citations import strip_citations
from .llm import ask_with_usage

CORRECTNESS_PROMPT = """You are a strict evaluator of answers from a question-answering assistant.
You compare an ANSWER with a REFERENCE answer written by an expert who read the documents.

The ANSWER is correct if it gives the same facts as the REFERENCE, in any wording. Numbers written
as words or in another format count as the same: "27" = "twenty-seven", "15:00" = "3 pm".

The ANSWER is incorrect if it:
- contradicts the reference, or gives a different number, person, place or rule
- adds a claim that changes the answer, even if the rest is right
- doesn't answer the question that was asked
- refuses, when the reference gives an answer
- answers, when the reference says the documents don't answer it
- misses that part of the question isn't covered, when the reference says so

Extra true details that don't change the answer are fine.

Reply with JSON only, no other text:
{"reason": "<one sentence>", "correct": true or false}"""

FAITHFULNESS_PROMPT = """You are a strict evaluator checking whether an ANSWER is supported by the CONTEXT it was based on.

1. Split the ANSWER into its factual claims, as short sentences. A refusal, or a statement that
   the documents don't say something, is not a claim.
2. For each claim, decide whether the CONTEXT states it. It must actually say it, not just talk
   about the same topic: a rule for Lisbon does not support a claim about Berlin, and numbers
   must match exactly.

Reply with JSON only, no other text:
{"claims": [{"claim": "<short sentence>", "supported": true or false}]}
An answer without claims gets {"claims": []}."""


@dataclass
class Verdict:
    ok: bool | None                      # correct / faithful; None if the judge's reply couldn't be read
    reason: str = ""
    claims: list[dict] = field(default_factory=list)
    raw: str = ""


def _json(text: str) -> dict | None:
    """The first {...} object in a reply, even if the model wrapped it in prose or ``` fences."""
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def judge_correctness(question: str, reference: str, answer: str) -> Verdict:
    prompt = (f"<question>\n{question}\n</question>\n\n<reference>\n{reference}\n</reference>\n\n"
              f"<answer>\n{strip_citations(answer)}\n</answer>")
    raw, _ = ask_with_usage(prompt, system=CORRECTNESS_PROMPT, temperature=0.0)
    data = _json(raw)
    if not data or not isinstance(data.get("correct"), bool):
        return Verdict(None, "could not read the judge's reply", raw=raw)
    return Verdict(data["correct"], str(data.get("reason", "")), raw=raw)


def judge_faithfulness(context: str, answer: str) -> Verdict:
    prompt = f"<context>\n{context}\n</context>\n\n<answer>\n{strip_citations(answer)}\n</answer>"
    raw, _ = ask_with_usage(prompt, system=FAITHFULNESS_PROMPT, temperature=0.0)
    data = _json(raw)
    claims = data.get("claims") if data else None
    if not isinstance(claims, list) or not all(isinstance(c, dict) and isinstance(c.get("supported"), bool)
                                               for c in claims):
        return Verdict(None, "could not read the judge's reply", raw=raw)
    unsupported = [c.get("claim", "?") for c in claims if not c["supported"]]
    reason = (f"{len(claims) - len(unsupported)}/{len(claims)} claims supported" if claims else "no claims")
    if unsupported:
        reason += "; not supported: " + "; ".join(unsupported)
    return Verdict(not unsupported, reason, claims, raw)
