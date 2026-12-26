"""Day 29, script 3: how much traffic can one server process take?

Starts the API in a separate process (as 1_serve.py would), waits for /ready, then sends
POST /search requests from 1, 2, 4 and 8 clients at once and measures requests per second
and latency. /search is retrieval only (embedding, BM25, reranker), so no LLM is involved
and the numbers are about your machine, not about a model's speed.

Run from the repo root:
    python 29_Day_Deploying_Your_RAG_App/code/3_load_test.py
    python 29_Day_Deploying_Your_RAG_App/code/3_load_test.py --requests 80 --clients 1 4 16
    python 29_Day_Deploying_Your_RAG_App/code/3_load_test.py --url http://127.0.0.1:8000   (a server you started)
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from ask_my_docs import config
from ask_my_docs.tracing import percentile

TOKEN = "load-test-token"
RESULTS = config.CACHE_DIR / "day29_load.json"  # for the chart
HERE = Path(__file__).resolve().parent


def questions() -> list[str]:
    path = config.EVAL_DIR / "ask_my_docs_eval.jsonl"
    return [json.loads(line)["question"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def start_server(port: int, token: str) -> subprocess.Popen:
    env = dict(os.environ, ASK_MY_DOCS_TOKENS=f"{token}:employee", ASK_MY_DOCS_TRACE_SAMPLE="0")
    return subprocess.Popen([sys.executable, str(HERE / "1_serve.py"), "--port", str(port)], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def wait_until_ready(client: httpx.Client, seconds: float = 600) -> float:
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        try:
            if client.get("/ready").status_code == 200:
                return time.perf_counter() - start
        except httpx.TransportError:
            pass  # not listening yet
        time.sleep(0.5)
    raise SystemExit("the server didn't get ready in time")


def level(client: httpx.Client, clients: int, items: list[str], token: str) -> dict:
    """Send every question in items, `clients` at a time. Latency is measured per request."""
    headers = {"Authorization": f"Bearer {token}"}

    def one(question: str) -> tuple[float, int]:
        start = time.perf_counter()
        response = client.post("/search", json={"question": question}, headers=headers)
        return (time.perf_counter() - start) * 1000, response.status_code

    start = time.perf_counter()
    with ThreadPoolExecutor(clients) as pool:
        results = list(pool.map(one, items))
    took = time.perf_counter() - start
    latencies = sorted(ms for ms, _ in results)
    return {"clients": clients, "requests": len(items), "errors": sum(code != 200 for _, code in results),
            "rps": round(len(items) / took, 1), "p50_ms": round(percentile(latencies, 50), 1),
            "p95_ms": round(percentile(latencies, 95), 1)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", help="test a server you started (with a token for user 'employee' in --token)")
    parser.add_argument("--token", default=TOKEN)
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--requests", type=int, default=66, help="requests per level")
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 2, 4, 8])
    args = parser.parse_args()

    server = None if args.url else start_server(args.port, args.token)
    url = args.url or f"http://127.0.0.1:{args.port}"
    pool = questions()
    items = [pool[i % len(pool)] for i in range(args.requests)]
    try:
        with httpx.Client(base_url=url, timeout=120,
                          limits=httpx.Limits(max_connections=max(args.clients))) as client:
            print(f"\nServer: {url}" + ("" if args.url else f"  (ready after {wait_until_ready(client):.1f} s)"))
            level(client, 1, pool[:5], args.token)  # warm up: first requests are slower
            print(f"{args.requests} POST /search requests per level, {len(pool)} different questions\n")
            print(f"{'clients':>8}{'req/s':>8}{'p50 ms':>9}{'p95 ms':>9}{'errors':>8}")
            rows = []
            for clients in args.clients:
                row = level(client, clients, items, args.token)
                rows.append(row)
                print(f"{row['clients']:>8}{row['rps']:>8}{row['p50_ms']:>9}{row['p95_ms']:>9}{row['errors']:>8}")
    finally:
        if server:
            server.terminate()
            server.wait(10)

    first, last = rows[0], rows[-1]
    print(f"\nFrom {first['clients']} to {last['clients']} clients: {first['rps']} -> {last['rps']} req/s, and the median request "
          f"took {last['p50_ms'] / first['p50_ms']:.1f}x as long.")
    print("When req/s stops growing, the server is saturated: extra clients only wait in line.")
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
