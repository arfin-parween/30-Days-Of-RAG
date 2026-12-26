"""Day 29, script 1: serve Ask My Docs as an HTTP API.

Starts uvicorn with the FastAPI app in ask_my_docs/api.py. Open http://127.0.0.1:8000/docs
for the interactive docs. Everything is set by environment variables (see the README):
ASK_MY_DOCS_TOKENS, LLM_BASE_URL, LLM_MODEL, LLM_TIMEOUT, ASK_MY_DOCS_SECURITY_DOCS ...

Run from the repo root:
    python 29_Day_Deploying_Your_RAG_App/code/1_serve.py                      (http://127.0.0.1:8000)
    python 29_Day_Deploying_Your_RAG_App/code/1_serve.py --host 0.0.0.0       (reachable from other machines)
    python 29_Day_Deploying_Your_RAG_App/code/1_serve.py --workers 2          (two processes, each with its own index)
    python 29_Day_Deploying_Your_RAG_App/code/1_serve.py --warm-up            (download models, build the index, exit)
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    parser.add_argument("--workers", type=int, default=int(os.getenv("WORKERS", "1")))
    parser.add_argument("--warm-up", action="store_true", help="prepare everything a first request needs, then exit")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(message)s")

    if args.warm_up:
        from ask_my_docs.api import warm_up
        warm_up()
        return

    # uvicorn imports the app by name in each worker, so it needs this folder on the path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    uvicorn.run("ask_my_docs.api:create_app", factory=True, host=args.host, port=args.port,
                workers=args.workers, log_level="info", proxy_headers=True)


if __name__ == "__main__":
    main()
