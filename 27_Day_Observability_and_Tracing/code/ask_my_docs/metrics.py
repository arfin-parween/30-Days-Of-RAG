"""Answer metrics that need no LLM, and how to compare any metric with human labels (Day 17).

Metrics: does an answer match the reference?
    token_f1()        word overlap with a reference answer (the SQuAD metric)
    similarity()      embedding cosine between answer and reference

Agreement: does a metric agree with people?
    agreement()       accuracy, Cohen's kappa, and the two kinds of mistakes
"""

import re
from collections import Counter
from dataclasses import dataclass

from .embeddings import embed, normalize

STOPWORDS = {"a", "an", "the", "is", "are", "of", "to", "in", "on", "for", "and", "or", "it", "you", "your", "i"}


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+(?:[.:,][0-9]+)*", text.lower().replace("’", "'"))
    return [w for w in words if w not in STOPWORDS]


def token_f1(answer: str, reference: str) -> float:
    """Harmonic mean of word precision and recall against the reference, 0 to 1."""
    a, r = _tokens(answer), _tokens(reference)
    common = sum((Counter(a) & Counter(r)).values())
    if not common:
        return 0.0
    precision, recall = common / len(a), common / len(r)
    return 2 * precision * recall / (precision + recall)


def similarity(answers: list[str], references: list[str]) -> list[float]:
    """Cosine similarity of each answer with its reference (embedding model from Day 3)."""
    a, r = normalize(embed(answers)), normalize(embed(references))
    return [float(x) for x in (a * r).sum(axis=1)]


@dataclass
class Agreement:
    n: int
    accuracy: float
    kappa: float          # agreement corrected for chance: 1 = perfect, 0 = no better than chance
    false_pass: int       # metric said yes, people said no: the dangerous mistake
    false_fail: int       # metric said no, people said yes

    def row(self) -> str:
        return f"{self.accuracy:>9.0%}{self.kappa:>8.2f}{self.false_pass:>11}{self.false_fail:>11}"


HEADER = f"{'accuracy':>9}{'kappa':>8}{'false pass':>11}{'false fail':>11}"


def agreement(predicted: list[bool], human: list[bool]) -> Agreement:
    """How well a metric's yes/no verdicts match human labels."""
    n = len(human)
    agree = sum(p == h for p, h in zip(predicted, human)) / n
    p_yes, h_yes = sum(predicted) / n, sum(human) / n
    chance = p_yes * h_yes + (1 - p_yes) * (1 - h_yes)
    kappa = (agree - chance) / (1 - chance) if chance < 1 else 1.0
    return Agreement(n, agree, kappa,
                     sum(p and not h for p, h in zip(predicted, human)),
                     sum(h and not p for p, h in zip(predicted, human)))
