"""Day 25, script 3: is retrieval over MCP the same retrieval, and what does the protocol cost?

Runs the 61 questions of Weeks 1-2 twice: calling v2's index directly in Python, and
calling the search_docs tool of the MCP server over stdio, as a client would. Same
questions, same index, same k: the results should be identical. The difference is time
(every call is JSON-RPC through a pipe, with arguments validated and results serialized)
and what comes back (JSON, which a client's LLM then reads as tokens).

Run from the repo root:
    python 25_Day_RAG_over_MCP/code/3_scorecard_over_mcp.py
"""

import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

from mcp import Client, StdioServerParameters

from ask_my_docs import config
from ask_my_docs.evaluate import is_hit, load_eval_set
from ask_my_docs.scorecard import V2, build_index, load_documents, search

SERVER = Path(__file__).with_name("1_ask_my_docs_server.py")
SETS = ("ask_my_docs_eval", "exact_terms", "messy_questions")


class Hit:
    """Enough of a Chunk for is_hit(): the source and the text."""

    def __init__(self, result: dict):
        self.source, self.title, self.text = result["source"], result["section"], result["text"]


def summary(name: str, ranks: list, times: list, sizes: list) -> None:
    hit1 = sum(r == 1 for r in ranks)
    hit3 = sum(r is not None for r in ranks)
    print(f"   {name:<20} hit@1 {hit1}/{len(ranks)}   hit@3 {hit3}/{len(ranks)}   "
          f"median {statistics.median(times) * 1000:>4.0f} ms   p90 {sorted(times)[int(len(times) * 0.9)] * 1000:>4.0f} ms"
          + (f"   {statistics.mean(sizes):>6,.0f} characters of JSON per call" if sizes else ""))


async def main() -> None:
    documents = load_documents(V2)
    index = build_index(V2, documents)
    items = [i for f in SETS for i in load_eval_set(documents, config.EVAL_DIR / f"{f}.jsonl")]
    search(index, items[0]["question"])  # load the reranker before timing

    direct, direct_times, labels_direct = [], [], []
    for item in items:
        t0 = time.perf_counter()
        hits = search(index, item["question"])
        direct_times.append(time.perf_counter() - t0)
        direct.append(next((r for r, (c, _) in enumerate(hits, start=1) if is_hit(c, item)), None))
        labels_direct.append([c.label() for c, _ in hits])

    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)])
    t0 = time.perf_counter()
    async with Client(params) as client:
        startup = time.perf_counter() - t0
        await client.call_tool("search_docs", {"query": items[0]["question"]})  # warm up, like above
        over_mcp, mcp_times, sizes, labels_mcp = [], [], [], []
        for item in items:
            t0 = time.perf_counter()
            result = await client.call_tool("search_docs", {"query": item["question"]})
            mcp_times.append(time.perf_counter() - t0)
            results = result.structured_content["results"]
            sizes.append(len(json.dumps(result.structured_content, ensure_ascii=False)))
            over_mcp.append(next((r for r, h in enumerate(results, start=1) if is_hit(Hit(h), item)), None))
            labels_mcp.append([h["label"] for h in results])

    print(f"\nThe 61 questions of Weeks 1-2, k=3 (the server started and connected in {startup:.1f} s):\n")
    summary("v2, in Python", direct, direct_times, [])
    summary("v2, over MCP", over_mcp, mcp_times, sizes)
    same = sum(a == b for a, b in zip(labels_direct, labels_mcp))
    overhead = [m - d for m, d in zip(mcp_times, direct_times)]
    print(f"\n   same 3 sections in the same order: {same}/{len(items)}")
    print(f"   protocol overhead per call: median {statistics.median(overhead) * 1000:.0f} ms")
    print(f"   JSON per call ≈ {statistics.mean(sizes) / 4:,.0f} tokens for the client's LLM to read "
          "(rough rule: 4 characters per token)")


if __name__ == "__main__":
    asyncio.run(main())
