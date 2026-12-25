"""Day 24, script 3: what goes wrong in an agent loop, and the code that catches it.

An LLM in a loop can repeat itself forever, never decide to answer, reply with something
that isn't an action, cite a source it never saw, invent a number, or hand a "calculation"
that is really code. Each case below is played by a scripted policy, so it runs the same
every time and needs no LLM, through the real run_agent() and tools.

Run from the repo root:
    python 24_Day_Agentic_RAG/code/3_guardrails.py
"""

from ask_my_docs.agent import ReplayPolicy, calculate, run_agent
from ask_my_docs.graph import KnowledgeGraph
from ask_my_docs.scorecard import V2, build_index, load_documents


def broken_json(question, steps):
    """A policy whose LLM never produces a valid action: 2 attempts (one retry), both rejected."""
    return None, 2, 0, "no JSON object found in the reply"


CASES = [
    ("Repeats the same search", ReplayPolicy([("search", "dogs")] * 4), {}),
    ("Never decides to answer", ReplayPolicy([("search", f"office rule {n}") for n in range(10)]), {}),
    ("Reads too much", ReplayPolicy([("graph", "tools"), ("graph", "people"), ("graph", "Lisbon"),
                                    ("search", "travel policy")]), {"budget": 4000}),
    ("Replies with no valid action", broken_json, {}),
    ("Cites a source it never saw", ReplayPolicy([("search", "dogs in the office")],
                                                 "Dogs are welcome on Tuesdays and Thursdays [1]. "
                                                 "Register them with Marta Sousa [4]."), {}),
    ("Invents a number", ReplayPolicy([("search", "dogs in the office")],
                                      "Dogs are welcome on 6 days a week [1]."), {}),
    ("Answers without looking", ReplayPolicy([], "You get 30 days of leave [1]."), {}),
]


def main() -> None:
    documents = load_documents(V2)
    index = build_index(V2, documents)
    graph = KnowledgeGraph.load()

    print("\nThe loop's limits:\n")
    for name, policy, limits in CASES:
        run = run_agent("A test question", index, graph, policy=policy, **limits)
        flags = []
        if run.citations and run.citations.invalid:
            flags.append(f"cites missing source {run.citations.invalid}")
        if run.check and run.check.unsupported_numbers:
            flags.append(f"number not in any source: {', '.join(run.check.unsupported_numbers)}")
        flags += run.warnings
        print(f"   {name:<30} {run.tool_calls} tool calls, {run.llm_calls} LLM calls  →  stopped: {run.stop}")
        for flag in flags:
            print(f"   {'':<30} ⚠️  {flag}")

    print("\nThe calculator runs arithmetic, nothing else:\n")
    for expression in ["1150 - 1100", "1,150 - 2 * 190", "(55 + 42) * 3", "1150 / 0",
                       "2 ** 1000000", "__import__('os').system('del *')", "open('.env').read()"]:
        print(f"   {expression:<36} → {calculate(expression)}")


if __name__ == "__main__":
    main()
