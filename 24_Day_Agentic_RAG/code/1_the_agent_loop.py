"""Day 24, script 1: one question, answered by an agent, step by step.

At every step the LLM sees the question and everything found so far (the scratchpad),
and picks one action: search, graph, calculate or answer. The loop runs the action and
adds what came back. It's the same retriever as v2; what's new is who decides what to retrieve.

With an LLM configured, your LLM drives the loop. Without one (or with --replay), the
handwritten plan for the question in data/eval/agent_plans.jsonl is replayed through the
same tools, so you can see the loop and its real observations without a model.

Run from the repo root:
    python 24_Day_Agentic_RAG/code/1_the_agent_loop.py
    python 24_Day_Agentic_RAG/code/1_the_agent_loop.py --replay
    python 24_Day_Agentic_RAG/code/1_the_agent_loop.py "Who do I tell if I want to bring my dog to the Lisbon office?"
"""

import argparse
import json
import time

from ask_my_docs import config
from ask_my_docs.agent import ReplayPolicy, llm_policy, run_agent
from ask_my_docs.graph import KnowledgeGraph
from ask_my_docs.scorecard import V2, build_index, load_documents

PLANS = config.EVAL_DIR / "agent_plans.jsonl"
DEFAULT = "If I book the classroom course in Berlin, how much of my yearly learning budget is left?"


def show(observation: str) -> str:
    """The sources an observation brought (their full text is in the scratchpad), or the observation itself."""
    rows = [row for row in observation.splitlines() if row[:1] == "[" and "]" in row[:5]] or observation.splitlines()
    return "\n".join(f"      {row[:110]}" for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", default=DEFAULT)
    parser.add_argument("--replay", action="store_true", help="replay the handwritten plan instead of asking an LLM")
    args = parser.parse_args()

    documents = load_documents(V2)
    index = build_index(V2, documents)
    graph = KnowledgeGraph.load()
    plans = {p["question"]: p["plan"] for p in map(json.loads, PLANS.read_text(encoding="utf-8").splitlines())}
    replay = args.replay or not config.LLM_BASE_URL
    if replay and args.question not in plans:
        raise SystemExit("No LLM configured and no handwritten plan for this question: "
                         "configure an LLM (Day 1), or ask one of the questions in agent_plans.jsonl")
    policy = ReplayPolicy(plans[args.question]) if replay else llm_policy

    print(f"\n🤖 {'replaying the handwritten plan (no LLM)' if replay else f'agent: {config.LLM_MODEL}'}")
    print(f"❓ {args.question}\n")
    start = time.perf_counter()
    run = run_agent(args.question, index, graph, policy=policy)
    seconds = time.perf_counter() - start
    for n, step in enumerate(run.steps, start=1):
        a = step.action
        retry = f"  (after {step.retries} invalid repl{'y' if step.retries == 1 else 'ies'})" if step.retries else ""
        print(f"Step {n}  💭 {a.thought}{retry}")
        print(f"   ▶ {a.tool}: {a.input}")
        if a.tool != "answer":
            print(show(step.observation))
        print()

    print(f"⏹  stopped: {run.stop}")
    if run.answer is not None and not replay:
        print(f"\n💬 {run.answer}\n")
        c = run.citations
        print(f"   {'✅' if c.ok else '⚠️ '} citations: cited {c.cited or 'none'}"
              + (f", invalid {c.invalid}" if c.invalid else "") + (f", {len(c.uncited)} uncited" if c.uncited else ""))
        print(f"   {'✅' if run.check.ok else '⚠️ '} {run.check.summary(expect_quotes=False)}")
    for warning in run.warnings:
        print(f"   ⚠️  {warning}")
    print("\n   sources seen:")
    for n, (chunk, _) in enumerate(run.sources, start=1):
        print(f"   [{n}] {chunk.label()}")
    print(f"\n   💸 {run.llm_calls} LLM calls · {run.tool_calls} tool calls · "
          f"{run.prompt_chars:,} characters sent to the LLM in all · {seconds:.1f} s")


if __name__ == "__main__":
    main()
