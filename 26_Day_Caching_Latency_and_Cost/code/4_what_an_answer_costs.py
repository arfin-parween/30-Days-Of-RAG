"""Day 26, script 4: what an answer costs in tokens, and what changes it.

An LLM provider charges per token: input tokens (the prompt) and output tokens (the reply),
usually at different prices. This script counts the input tokens Ask My Docs really sends
(cl100k estimate), for different k and for the Day 24 agent, and turns them into a cost
per 1,000 questions at the prices you give it.

It also measures how much of each prompt is an exact repeat of an earlier prompt's start.
Many providers cache such prefixes and charge less for them (prompt caching), so a prompt
that starts with what doesn't change (the system prompt) costs less to send again.

The default prices are EXAMPLES, not any provider's real prices: pass your own.
The reply length is an assumption too (--output-tokens): take it from your logs.

Run from the repo root:
    python 26_Day_Caching_Latency_and_Cost/code/4_what_an_answer_costs.py
    python 26_Day_Caching_Latency_and_Cost/code/4_what_an_answer_costs.py --price-in 0.15 --price-out 0.60
"""

import argparse
import json
import os
import statistics

from ask_my_docs import config
from ask_my_docs.agent import AGENT_PROMPT, Action, ReplayPolicy, agent_prompt, run_agent
from ask_my_docs.cache import tokens
from ask_my_docs.evaluate import load_eval_set
from ask_my_docs.graph import KnowledgeGraph
from ask_my_docs.prompt import PROMPTS, build_context, build_prompt
from ask_my_docs.scorecard import V2, build_index, load_documents, search
from ask_my_docs.structured import schema_instructions

SETS = ("ask_my_docs_eval", "exact_terms", "messy_questions")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--price-in", type=float, default=1.00, help="dollars per million input tokens (example)")
    parser.add_argument("--price-out", type=float, default=4.00, help="dollars per million output tokens (example)")
    parser.add_argument("--output-tokens", type=int, default=80, help="reply length per LLM call (assumption)")
    args = parser.parse_args()

    def per_1000(input_tokens: float, calls: float = 1.0) -> float:
        return 1000 * (input_tokens * args.price_in + calls * args.output_tokens * args.price_out) / 1e6

    documents = load_documents(V2)
    index = build_index(V2, documents)
    items = [i for f in SETS for i in load_eval_set(documents, config.EVAL_DIR / f"{f}.jsonl")]
    system = tokens(PROMPTS["v3"])

    print(f"\nPrices: ${args.price_in:.2f} in, ${args.price_out:.2f} out per million tokens (examples: use yours) · "
          f"{args.output_tokens} output tokens per call (an assumption)\n")
    print(f"{'Ask My Docs v2.5, prompt v3':<30}{'input tokens':>13}{'cacheable prefix':>18}{'$ / 1,000 questions':>21}")
    rows = {}
    for k in (1, 3, 6):
        totals = []
        for item in items:
            hits = search(index, item["question"], k)
            totals.append(system + tokens(build_prompt(build_context(hits, numbered=True), item["question"])))
        median = statistics.median(totals)
        rows[f"k={k}"] = median
        print(f"{f'k={k}' + ('  (default)' if k == 3 else ''):<30}{median:>13,.0f}{system / median:>17.0%} "
              f"{per_1000(median):>20.2f}")

    # The Day 24 agent: every call re-sends the system prompt and the whole scratchpad so far
    graph = KnowledgeGraph.load()
    plans = [json.loads(line) for line in (config.EVAL_DIR / "agent_plans.jsonl").read_text(encoding="utf-8").splitlines()]
    fixed = tokens(AGENT_PROMPT + "\n\n" + schema_instructions(Action))
    calls, inputs, repeated = [], [], []
    for plan in plans:
        run = run_agent(plan["question"], index, graph, policy=ReplayPolicy(plan["plan"]))
        prompts = [agent_prompt(plan["question"], run.steps[:n]) for n in range(len(run.steps))]
        total, again = 0, 0
        for n, prompt in enumerate(prompts):
            total += fixed + tokens(prompt)
            shared = os.path.commonprefix([prompts[n - 1], prompt]) if n else ""
            again += fixed + tokens(shared)  # the system prompt, plus what the last call already sent
        calls.append(len(prompts))
        inputs.append(total)
        repeated.append(again / total)
    agent_in, agent_calls = statistics.mean(inputs), statistics.mean(calls)
    print(f"{f'agent, {agent_calls:.1f} calls (Day 24)':<30}{agent_in:>13,.0f}{statistics.mean(repeated):>17.0%} "
          f"{per_1000(agent_in, agent_calls):>20.2f}")
    print("   cacheable prefix: the start of the prompt that's identical to a prompt sent before (v2: the system\n"
          "   prompt, the same for every question; the agent: the system prompt plus the scratchpad it already sent)")

    base = per_1000(rows["k=3"])
    print("\nWhat changes the bill, starting from k=3:")
    print(f"   an exact cache that answers 20% of questions        ${base * 0.8:>7.2f}  (-20%: hits cost nothing)")
    print(f"   k=1 instead of 3 (if quality allows)                ${per_1000(rows['k=1']):>7.2f}")
    print(f"   k=6 instead of 3                                    ${per_1000(rows['k=6']):>7.2f}")
    print(f"   the agent instead of one call                       ${per_1000(agent_in, agent_calls):>7.2f}")
    print(f"   output tokens: {args.output_tokens * args.price_out / (rows['k=3'] * args.price_in + args.output_tokens * args.price_out):.0%} "
          f"of the k=3 cost come from the reply, at these prices")


if __name__ == "__main__":
    main()
