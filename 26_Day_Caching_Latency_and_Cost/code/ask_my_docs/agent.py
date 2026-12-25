"""Agentic RAG: the LLM decides what to search for, which tool to use, and when to stop (Day 24).

Every pipeline so far ran the same steps for every question: retrieve, then answer.
An agent runs a loop instead. At each step the LLM sees the question and everything it
has found so far, and picks one action:

    search     a query for the Ask My Docs index: up to 3 sections, numbered [1], [2], ...
    graph      an entity (or "tools", "people", ...): every fact the knowledge graph has (Day 23)
    calculate  arithmetic, done by code, not by the LLM
    answer     the final answer, citing source numbers

The loop is ordinary code, and so are its limits. An agent without limits loops, wanders
and runs up cost, so run_agent() stops on: an answer, the step limit, a repeated action
(after one warning), an invalid reply (after one retry), or the context budget.

    Action          one step, as JSON: {"thought": ..., "tool": ..., "input": ...}
    Toolbox         the tools, and every source seen so far (numbered once per question)
    run_agent()     the loop; works with any policy: something that picks the next action
    llm_policy      the LLM picks (needs an LLM)
    ReplayPolicy    replays a fixed list of actions: a handwritten plan, a test (no LLM)
    calculate()     safe arithmetic: numbers and + - * / % ( ), nothing else
"""

import ast
import operator
import re
import time
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel

from . import config
from .chunkers import Chunk
from .citations import CitationReport, check_citations
from .graph import TYPE_WORDS, KnowledgeGraph, facts_chunk
from .grounding import Check, check
from .metadata import CURRENT_ONLY

MAX_STEPS = 6            # actions before the agent must stop (the answer doesn't count)
CONTEXT_BUDGET = 12_000  # characters of observations; past this, the agent is stopped
SEARCH_K = 3

AGENT_PROMPT = """You are a research agent answering questions about a company's documents.
You can't see the documents. Use the tools to find facts, one step at a time.

Tools:
- search: the input is a short search query. Returns up to 3 document sections, numbered
  [1], [2], ... A section keeps its number for the whole question.
- graph: the input is a person, place, team, tool or policy, or one of: tools, people,
  courses, teams. Returns every fact the knowledge graph has about it, as one numbered source.
- calculate: the input is arithmetic, like 1150 - 1100. Use it for every calculation.
- answer: the input is your final answer, with a source number like [2] after every sentence.
  If the documents don't have the answer, answer "I don't know based on the documents."

Rules:
1. Search before you answer. If a section points to another fact (a role, a tool, a
   place, another policy), search for that fact next.
2. Search with short queries that name what you're looking for, not the whole question.
3. Don't repeat an action. When you have the facts you need, answer.
4. Use only facts from the observations, and cite the source number of each one."""


class Action(BaseModel):
    thought: str
    tool: Literal["search", "graph", "calculate", "answer"]
    input: str


@dataclass
class Step:
    action: Action
    observation: str
    seconds: float = 0.0
    usage: dict = field(default_factory=dict)
    retries: int = 0  # invalid replies before this action


@dataclass
class AgentRun:
    question: str
    steps: list[Step] = field(default_factory=list)
    sources: list[tuple[Chunk, float]] = field(default_factory=list)
    answer: str | None = None
    stop: str = ""                       # why the loop ended
    llm_calls: int = 0
    tool_calls: int = 0                  # actions that ran (a refused repeat doesn't)
    prompt_chars: int = 0                # characters sent to the LLM, all calls together
    citations: CitationReport | None = None
    check: Check | None = None
    warnings: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ calculate


OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
             ast.Div: operator.truediv, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos}


def calculate(expression: str) -> str:
    """Arithmetic only. Never eval() what an LLM wrote: it could be any Python at all."""
    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](value(node.left), value(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](value(node.operand))
        raise ValueError(f"not allowed: {ast.dump(node)[:40]}")

    text = expression.replace(",", "").replace("€", "").strip()
    try:
        result = value(ast.parse(text, mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError) as error:
        return f"Error: {error}. Use only numbers and + - * / % ( )."
    return f"{text} = {int(result) if float(result).is_integer() else round(result, 4)}"


# ------------------------------------------------------------------ the tools


class Toolbox:
    """The agent's tools, and the sources it has seen, numbered in the order it saw them."""

    def __init__(self, index, graph: KnowledgeGraph | None = None, k: int = SEARCH_K):
        self.index, self.graph, self.k = index, graph, k
        self.sources: list[tuple[Chunk, float]] = []

    def _number(self, chunk: Chunk) -> tuple[int, bool]:
        for n, (seen, _) in enumerate(self.sources, start=1):
            if (seen.source, seen.title, seen.text) == (chunk.source, chunk.title, chunk.text):
                return n, False
        self.sources.append((chunk, 0.0))
        return len(self.sources), True

    def search(self, query: str) -> str:
        parts = []
        for chunk, _ in self.index.search(query, self.k, where=CURRENT_ONLY):
            n, new = self._number(chunk)
            parts.append(f"[{n}] {chunk.label()}\n{chunk.text}" if new else f"[{n}] {chunk.label()} (seen above)")
        return "\n\n".join(parts) or "No results."

    def lookup(self, name: str) -> str:
        if self.graph is None:
            return "No knowledge graph is loaded."
        wanted = name.strip().lower()
        for type_, words in TYPE_WORDS.items():
            if wanted in words:
                members = [e for e, info in self.graph.entities.items() if info["type"] == type_]
                facts = [t for t in self.graph.triples if t.subject in members or t.object in members]
                return self._facts(f"every {type_.lower()}", facts)
        linked = self.graph.link(name) or [e for e in self.graph.entities if wanted in e.lower()]
        if not linked:
            return f'Nothing in the graph about "{name}". Try a search.'
        return self._facts(f"everything about {linked[0]}", self.graph.touching[linked[0]])

    def _facts(self, title: str, facts) -> str:
        chunk = facts_chunk(title, facts)
        n, new = self._number(chunk)
        return f"[{n}] {chunk.label()}\n{chunk.text}" if new else f"[{n}] {chunk.label()} (seen above)"

    def run(self, action: Action) -> str:
        if action.tool == "search":
            return self.search(action.input)
        if action.tool == "graph":
            return self.lookup(action.input)
        return calculate(action.input)


# ------------------------------------------------------------------ policies: who picks the next action


def scratchpad(steps: list[Step]) -> str:
    """Everything the agent did so far, as the LLM sees it at the next step."""
    lines = []
    for n, step in enumerate(steps, start=1):
        a = step.action
        lines.append(f"Step {n}\nThought: {a.thought}\nAction: {a.tool}: {a.input}\nObservation:\n{step.observation}\n")
    return "\n".join(lines)


def agent_prompt(question: str, steps: list[Step]) -> str:
    done = scratchpad(steps) or "(no steps yet)\n"
    return f"Question: {question}\n\n<steps>\n{done}</steps>\n\nWhat is your next step?"


def llm_policy(question: str, steps: list[Step]):
    """The LLM picks the next action, as JSON validated against Action (one retry, Day 19)."""
    from .structured import ask_structured, schema_instructions

    prompt = agent_prompt(question, steps)
    result = ask_structured(prompt, Action, system=AGENT_PROMPT)
    chars = (len(AGENT_PROMPT) + len(schema_instructions(Action)) + len(prompt)) * result.attempts
    return result.value, result.attempts, chars, (result.errors[-1] if result.errors else "")


class ReplayPolicy:
    """Replays fixed actions, then answers with a placeholder: a handwritten plan, or a test."""

    def __init__(self, actions: list[tuple[str, str]], answer: str = "(replay: no LLM wrote an answer)"):
        self.actions, self.final = list(actions), answer

    def __call__(self, question: str, steps: list[Step]):
        n = len(steps)
        tool, text = self.actions[n] if n < len(self.actions) else ("answer", self.final)
        chars = len(AGENT_PROMPT) + len(agent_prompt(question, steps))  # what an LLM would have read
        return Action(thought="(replayed)", tool=tool, input=text), 1, chars, ""


# ------------------------------------------------------------------ the loop


def run_agent(question: str, index, graph: KnowledgeGraph | None = None, policy=llm_policy,
              max_steps: int = MAX_STEPS, budget: int = CONTEXT_BUDGET) -> AgentRun:
    tools = Toolbox(index, graph)
    run = AgentRun(question)
    done, warned = set(), False
    while True:
        if len(run.steps) >= max_steps:
            run.stop = f"step limit ({max_steps} steps)"
            break
        t0 = time.perf_counter()
        action, attempts, chars, error = policy(question, run.steps)
        run.llm_calls += attempts
        run.prompt_chars += chars
        if action is None:
            run.stop = f"invalid reply after {attempts} attempts: {error}"
            break
        if action.tool == "answer":
            run.steps.append(Step(action, "", time.perf_counter() - t0, retries=attempts - 1))
            run.answer, run.stop = action.input, "answered"
            break
        key = (action.tool, " ".join(action.input.lower().split()))
        if key in done:
            if warned:
                run.steps.append(Step(action, "(not run: repeated again)", time.perf_counter() - t0))
                run.stop = "repeated an action twice"
                break
            warned = True
            observation = "You already did exactly this. Do something else, or answer."
        else:
            done.add(key)
            observation = tools.run(action)
            run.tool_calls += 1
        run.steps.append(Step(action, observation, time.perf_counter() - t0, retries=attempts - 1))
        if sum(len(s.observation) for s in run.steps) > budget:
            run.stop = f"context budget ({budget:,} characters)"
            break
    run.sources = tools.sources
    if run.answer is not None:
        # The same checks as every Ask My Docs answer (Days 15-16). A computed number is
        # grounded by its calculate step, so those observations count as context too.
        context = "\n".join(c.text for c, _ in run.sources)
        context += "\n" + "\n".join(s.observation for s in run.steps if s.action.tool == "calculate")
        run.citations = check_citations(run.answer, [], run.sources)
        run.check = check(re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", "", run.answer), None, context, question)
        if not any(s.action.tool in ("search", "graph") for s in run.steps):
            run.warnings.append("answered without looking anything up")
    return run
