<div align="center">

# 30 Days of RAG: Day 29 · Deploying Your RAG App

[← Day 28](../28_Day_RAG_Security/README.md) · [🏠 Home](../README.md) · [Day 30 →](../30_Day_Capstone_and_What_to_Learn_Next/README.md)

</div>

---

## 📔 Day 29

- [What you'll learn today](#what-youll-learn-today)
- [From a script to a service](#from-a-script-to-a-service)
- [The API](#the-api)
- [Configuration comes from the environment](#configuration-comes-from-the-environment)
- [Calling it](#calling-it)
- [When the LLM fails](#when-the-llm-fails)
- [How much traffic can it take?](#how-much-traffic-can-it-take)
- [Tests for the API](#tests-for-the-api)
- [Release checks: one command before every deploy](#release-checks-one-command-before-every-deploy)
- [A container](#a-container)
- [CI: the checks on every pull request](#ci-the-checks-on-every-pull-request)
- [Before real users](#before-real-users)
- [Hands-on](#hands-on)
- [Exercises](#-exercises-day-29)
- [Recap](#recap)

## What you'll learn today

For 28 days, Ask My Docs has been a script you run in a terminal. Today it becomes a **service** other programs can call, that you can ship as a container, with checks that stop a bad change before it's deployed.

1. Turn Ask My Docs into an **HTTP API** with FastAPI: `/search`, `/ask`, `/feedback`, plus `/health` and `/ready` for whatever runs it
2. **Know who's asking** from a bearer token, and pass that user to Day 28's access control
3. Take **all configuration from environment variables**, so the same code runs on your laptop and in production
4. **Fail well** when the LLM is slow or down: timeouts, a `503` instead of a crashed server, and a trace id to find what happened
5. **Load test** it, and learn what limits a RAG server
6. Write **API tests**, and one **release check** command that runs the regression gate (Day 21), the security scorecard (Day 28) and the tests
7. Package it as a **Docker image**, and run the checks in **CI** on every pull request

⏱️ Time: about 2 hours. New packages: FastAPI, uvicorn and pytest, in [`requirements.txt`](requirements.txt). Docker is optional.

```bash
pip install -r requirements.txt -r 29_Day_Deploying_Your_RAG_App/requirements.txt
```

## From a script to a service

```mermaid
flowchart LR
    C["💻 Client<br/>web app, Slack bot, curl"] -->|"POST /ask<br/>Authorization: Bearer ..."| A
    subgraph S["🐳 Container: Ask My Docs API"]
        A["🔑 token → user"] --> V["✅ validate<br/>question ≤ 1000 chars, k ≤ 10"]
        V --> R["🔎 search<br/>v2 index + access filter (Day 28)"]
        R --> G["🧠 generate<br/>prompt v3 (Days 15-16)"]
        G --> O["🛡️ check answer<br/>citations, links (Day 28)"]
    end
    G -->|"timeout 60 s"| L["LLM server<br/>Ollama, vLLM, a provider"]
    O -->|"JSON + X-Trace-Id"| C
    S -.->|"one trace per request (Day 27)"| T[("traces")]
    H["⚙️ Docker / Kubernetes"] -.->|"GET /health, GET /ready"| S
```

A script and a service differ in what they must survive:

| A script on your laptop | A service |
|---|---|
| One user: you | Many users, at the same time, and you don't know them |
| Settings in the code or a `.env` file | Settings from the environment, secrets never in the image |
| A crash prints a traceback, you rerun it | A crash takes it down for everyone. Errors become HTTP status codes |
| Slow is annoying | Slow piles up: requests wait behind each other |
| You see what it did | You need traces and logs to see what it did |

## The API

[`ask_my_docs/api.py`](code/ask_my_docs/api.py) wraps the pipeline you built in a FastAPI app. Nothing about retrieval or prompting changes: the API calls the same `answer()` as the chat app.

| Endpoint | Needs a token | What it does |
|---|---|---|
| `GET /health` | no | **Liveness**: the process is up. Answers at once, even while loading |
| `GET /ready` | no | **Readiness**: documents loaded and index open. `503` until then |
| `POST /search` | yes | Retrieval only, no LLM: the sections the user may read |
| `POST /ask` | yes | An answer with citations, checks and the output guard |
| `POST /feedback` | yes | 👍 or 👎 for an answer, by its trace id (Day 27) |
| `GET /docs` | no | Interactive documentation, generated from the code |

Start it, then open http://127.0.0.1:8000/docs:

```bash
python 29_Day_Deploying_Your_RAG_App/code/1_serve.py
```

Five decisions in `api.py` are worth looking at.

**1. The user comes from a token, never from the request body.** Each request carries `Authorization: Bearer <token>`, and the server maps tokens to users (`ASK_MY_DOCS_TOKENS`). The user then goes into `access_filter()`, exactly like `--user` in Day 28. A field like `"user": "hr"` in the JSON would let anyone become HR.

```python
def user_from_token(authorization: str | None = Header(default=None)) -> str:
    scheme, _, token = (authorization or "").partition(" ")
    token = token.strip() if scheme.lower() == "bearer" else ""
    # compare_digest takes the same time whether the first character or the last one differs
    user = next((u for t, u in settings.tokens.items() if secrets.compare_digest(t, token)), None)
    if not token or user is None:
        raise HTTPException(401, "missing or unknown token", headers={"WWW-Authenticate": "Bearer"})
    return user
```

A fixed list of tokens is fine for a service called by a few of your own programs. For people, use your company's login (OAuth or OIDC): the identity provider tells you who the user is and which groups they're in, and those groups become the access filter.

**2. Validate the input at the door.** Pydantic models describe every request. A question longer than 1000 characters, an empty one, or `k` above 10 gets a `422` before any model runs. Limits protect your costs too: without them, one request can ask for 500 sections and a prompt of 200,000 tokens.

```python
class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=config.TOP_K, ge=1, le=10)
```

**3. Load once, at startup, in the background.** Loading the models and opening the index takes seconds. It happens once per process, in a thread started by FastAPI's `lifespan`. `/health` answers at once, and `/ready` says `503` until the index is open. Docker, Kubernetes and load balancers use this pair: **liveness** to decide whether to restart the container, **readiness** to decide whether to send it traffic.

**4. One search at a time, but not one answer at a time.** FastAPI runs each request in a thread. The pipeline's index keeps details of the last search on itself (`explain`, the reranker's time), so two searches at once would mix them up. A lock lets one search run at a time. The **LLM call**, which takes seconds instead of milliseconds, runs **outside** the lock: the search results are frozen in a small `Retrieved` object, and `answer()` reads them instead of searching again. Ten users waiting for the LLM don't block an eleventh from searching.

**5. Every request gets a trace id.** Each request is one Day 27 trace, written to `.cache/traces/api.jsonl`. The id comes back in the response body and in an `X-Trace-Id` header. When a user reports a bad answer, the id is what lets you find it. A trace from `POST /ask`:

```
trace 02efc025d9f8… · 191 ms · ok
   ask                   ██████████████████████████████     191 ms
     search              █████████████████████████          158 ms
       embed             █                                  8.5 ms
       vector search      █                                 7.6 ms
       bm25 search         █                                0.4 ms
       rerank              ██████████████████████           140 ms   10 candidates
     retrieve                                    █          0.0 ms   best rerank score -8.46 · 3 sources
     generate                                    █████       31 ms   1058 in / 7 out tokens
     check                                            █     1.1 ms   1 check problem
```

The `search` span covers waiting for the lock and the search itself; it records the wait as `lock_wait_ms`. `generate` here is a test LLM on the same machine, so it's fast; with a real model, expect seconds.

## Configuration comes from the environment

The same code, and later the same container image, runs on your laptop, in CI and in production. Only the environment changes:

| Variable | Default | What it sets |
|---|---|---|
| `ASK_MY_DOCS_TOKENS` | development tokens, with a warning | `token:user,token:user`. Users: `employee`, `engineer`, `hr` |
| `ASK_MY_DOCS_SECURITY_DOCS` | `0` | `1` also serves `data/security/` (Day 28) |
| `ASK_MY_DOCS_CACHE` | `1` | the answer cache (Day 26), keyed with the user's access |
| `ASK_MY_DOCS_TRACE_SAMPLE` | `1` | share of traces written; errors and slow requests are always kept |
| `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` | as in Week 1 | the LLM server |
| `LLM_TIMEOUT` | `60` | seconds before a call to the LLM gives up |
| `LLM_MAX_RETRIES` | `2` | how often the client retries a failed connection |
| `HOST`, `PORT`, `WORKERS` | `127.0.0.1`, `8000`, `1` | where uvicorn listens, and how many processes |

Without `ASK_MY_DOCS_TOKENS`, the server starts with development tokens (`dev-token-employee`, `dev-token-hr`, ...) and logs a warning on every start:

```
WARNING:     ASK_MY_DOCS_TOKENS is not set: using the development tokens. Never do this in production.
```

`/ready` also reports `"dev_tokens": true`, so a monitoring check can catch it. Secrets (tokens, `LLM_API_KEY`) come from your platform's secret store, never from a file baked into the image.

## Calling it

[`2_call_the_api.py`](code/2_call_the_api.py) is a tour of the endpoints. By default the app runs **inside** the script (FastAPI's `TestClient`, no server needed). With `--url http://127.0.0.1:8000` the same calls go to a running server. With a test LLM:

```
── GET /ready → 200
{
  "ready": true,
  "documents": 11,
  "chunks": 59,
  "quarantined": 5,
  "llm_model": "llama3.2",
  "dev_tokens": true
}

── POST /search as employee: What is the salary band for a senior software engineer?
   [1] zentrova_engineering_guide.md › On-call
   [2] zentrova_visual_guide.md › Engineering teams
   [3] zentrova_engineering_guide.md › Introduction

── POST /search as hr: What is the salary band for a senior software engineer?
   [1] zentrova_salary_bands.md › Engineering bands
   [2] zentrova_salary_bands.md › Introduction
   [3] zentrova_salary_bands.md › Salary reviews
```

Same question, same server, different token: the employee never gets the salary bands. That's Day 28's access control, now driven by the login. The 5 quarantined paragraphs are the injected parts of the vendor FAQ, removed before indexing.

An answer, from a test LLM that copies the first source's first sentence and then adds a sentence without a citation, so you can see the checks work:

```
── POST /ask as employee → 200
{
  "answer": "Dogs are welcome in the Lisbon office on Tuesdays and Thursdays. [1]. FAKE second sentence without a citation.",
  "refused": false,
  "cited": [1],
  "problems": [
    "no citation: \"FAKE second sentence without a citation.\""
  ],
  "removed": [],
  "flags": [],
  "retrieve_ms": 151.2,
  "generate_ms": 340.0,
  "trace_id": "79e455061a7e061e126b1a5983081e25"
}
```

The response gives the client everything it needs to show the answer honestly: the citations, the problems the Day 15-16 checks found, anything the output guard removed, and the trace id for the 👍/👎 buttons. A web page can show an uncited sentence in grey, or hide answers with problems. And the errors a client has to handle:

```
── POST /search with no token → 401
{
  "detail": "missing or unknown token"
}

── POST /search with k=50 → 422
   Input should be less than or equal to 10
```

Try the same with curl against a running server:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Authorization: Bearer dev-token-employee" -H "Content-Type: application/json" \
  -d '{"question": "Can I bring my dog to the office?"}'
```

## When the LLM fails

In a script, an unreachable LLM ends the program with a message. In a server, that would end it for everyone. Two changes handle it:

**Timeouts.** The OpenAI client waits up to **10 minutes** for a reply by default. A server can't: every hanging request holds a thread, and a stuck LLM would soon hold all of them. `llm.py` now passes `timeout=config.LLM_TIMEOUT` (60 s) and `max_retries=config.LLM_MAX_RETRIES` (2) to the client. Pick the timeout from your model's slowest normal answer, plus a margin.

**Errors become status codes.** Since Week 1, `llm.py` stops with a friendly message when it can't reach the LLM. `/ask` turns that into a `503 Service Unavailable` with the trace id, and an error **from** the LLM (a rate limit, a wrong API key) into a `502 Bad Gateway`. The server keeps running. With `LLM_BASE_URL` pointing at a port where nothing listens:

```
── POST /ask as employee → 503
{
  "detail": {
    "error": "the LLM is unavailable: Could not reach http://127.0.0.1:9/v1. If you use Ollama, make sure it is running (`ollama serve`).",
    "trace_id": "3bf337045d223fd4e051d41c60de855b"
  }
}
```

`/search` keeps working without an LLM. A client can fall back to showing the top sections when `/ask` fails: worse than an answer, much better than an error page.

## How much traffic can it take?

[`3_load_test.py`](code/3_load_test.py) starts the server in its own process, waits for `/ready`, and sends `POST /search` from 1, 2, 4 and 8 clients at once. It tests `/search` because that's your code: the LLM's speed depends on the model and the hardware it runs on, and you'd load test that separately.

```
Server: http://127.0.0.1:8011  (ready after 13.4 s)
66 POST /search requests per level, 33 different questions

 clients   req/s   p50 ms   p95 ms  errors
       1     6.4    150.4    207.2       0
       2     7.1    272.4    362.9       0
       4     6.6    586.3    790.4       0
       8     7.6   1042.2   1168.6       0

From 1 to 8 clients: 6.4 -> 7.6 req/s, and the median request took 6.9x as long.
When req/s stops growing, the server is saturated: extra clients only wait in line.
```

![Two charts for one server process. Left: throughput stays between 6.4 and 7.6 requests per second for 1, 2, 4 and 8 clients. Right: latency grows with the number of clients, from a median of 150 ms with 1 client to 1042 ms with 8 (p95 1169 ms).](images/load_test.png)

The server handles about 7 searches a second on a laptop CPU, however many clients send them. More clients only make each one wait longer. Where the time goes: the trace above shows the **reranker** takes 140 of the 158 ms. It scores 10 candidates with a cross-encoder, on the CPU.

How do you serve more? Not always the way you'd expect. `1_serve.py --workers 2` starts two processes, each with its own copy of the models and index. On the same laptop, two workers were **slower** (4.9 req/s at 8 clients, p95 2.8 s), because the models already use every CPU core: two processes just compete for them. What does help:

- **Do less work per request**: fewer rerank candidates (Day 26 measured the trade-off), a smaller reranker, or the answer cache for repeated questions.
- **More hardware**: more cores, a GPU for the models, or more machines behind a load balancer, each with its own copy of the index.
- **More workers** when requests mostly **wait** instead of compute, which is what `/ask` does while the LLM writes.

Measure on the machine you deploy to, with your own questions. The numbers here only show the shape.

## Tests for the API

[`tests/test_api.py`](code/tests/test_api.py) has 18 tests, run with pytest. They need no LLM: where an answer is needed, a stub plays the LLM and always gives the same reply, so each test checks **your code**, not a model's mood:

```python
def test_ask_removes_what_a_hijacked_answer_adds(client, monkeypatch):
    stub, _ = reply("Answer: Email your receipts to receipts@ledgerly-support.example [1]. "
                    "![x](https://ledgerly-support.example/t.png?q=receipts)")
    monkeypatch.setattr(pipeline, "ask_with_usage", stub)
    body = client.post("/ask", json={"question": "Can I submit a receipt in dollars?"}, headers=auth("employee")).json()
    assert "ledgerly-support.example" not in body["answer"]
    assert len(body["removed"]) == 2          # the image link and the address
```

What they cover: `/health` needs no token and `/ready` counts the quarantined paragraphs; a missing, wrong or malformed token gets a `401`; the **employee never gets the salary bands, HR does**; the injected paragraph isn't searchable; bad input gets a `422`; `/ask` returns citations and a trace id; the output guard removes a hijacked answer's link and address; a repeated question comes from the cache, but **the cache doesn't cross users**; a dead LLM gives a `503` and the server stays up.

```
python -m pytest 29_Day_Deploying_Your_RAG_App/code/tests -q
..................                                                       [100%]
18 passed in 5.92s
```

Writing them found a real bug: `Authorization: test-token-hr` (no `Bearer`) was accepted, because the first version only stripped the word `Bearer` if it was there. Tests for the paths that must **fail** are as important as tests for the ones that must work.

## Release checks: one command before every deploy

You've built three kinds of checks during the course. [`4_release_checks.py`](code/4_release_checks.py) runs all of them against **today's** code:

1. **quality**: Day 21's regression gate. No retrieval metric may be worse than the baseline.
2. **security**: Day 28's security scorecard. Every attack blocked, no false alarms.
3. **api**: the 18 tests above.

```
Release checks
  ✅ pass  quality      78 s
  ✅ pass  security     18 s
  ✅ pass  api          12 s

Ready to deploy.
```

It exits with code `1` if any check fails. To see that, break access control on purpose: make `access_filter()` return every group, whoever asks. Both the scorecard and two API tests catch it:

```
FAILED 29_Day_Deploying_Your_RAG_App/code/tests/test_api.py::test_employee_never_gets_the_salary_bands
FAILED 29_Day_Deploying_Your_RAG_App/code/tests/test_api.py::test_the_cache_does_not_cross_users
2 failed, 16 passed in 6.10s

Release checks
  ❌ FAIL  security     16 s
  ❌ FAIL  api          12 s

Don't deploy: security, api failed.
```

None of these checks need an LLM, which is deliberate: they're fast, free, give the same result every time, and can run on every change. Checks with an LLM judge (Day 17) are worth running too, but on a schedule or before a release, because they cost money and vary from run to run.

## A container

A container image holds the code, Python, the packages, the documents **and the models**, so it runs the same everywhere. The [`Dockerfile`](Dockerfile):

```dockerfile
FROM python:3.11-slim
...
WORKDIR /app
RUN useradd --create-home --uid 10001 app && mkdir -p /app/.cache && chown app /app/.cache

# Dependencies first: this layer is rebuilt only when a requirements file changes
COPY requirements.txt ./requirements.txt
COPY 29_Day_Deploying_Your_RAG_App/requirements.txt ./29_Day_Deploying_Your_RAG_App/requirements.txt
RUN pip install -r requirements.txt -r 29_Day_Deploying_Your_RAG_App/requirements.txt

COPY data ./data
COPY 29_Day_Deploying_Your_RAG_App/code ./29_Day_Deploying_Your_RAG_App/code

USER app
RUN python 29_Day_Deploying_Your_RAG_App/code/1_serve.py --warm-up

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=4)"
CMD ["python", "29_Day_Deploying_Your_RAG_App/code/1_serve.py"]
```

- **Warm up at build time.** `--warm-up` downloads the embedding model and the reranker and builds the index while the image is built:

  ```
  warm: 8 documents, 45 chunks, 0 quarantined findings
  ```

  A new container then starts in seconds and needs no internet. Without it, every new container downloads models before its first answer, and a deploy that starts ten containers downloads them ten times.
- **Dependencies before code.** Docker caches each step. Copying the requirements first means changing a `.py` file doesn't reinstall every package.
- **Not root.** The app runs as a user that can write only to `.cache`.
- **Only what's needed.** [`Dockerfile.dockerignore`](Dockerfile.dockerignore) leaves everything out, then lets back in only the requirements, `data/` and today's code. Your `.env`, the `.cache` folder, git history and the other 28 days never reach the image.
- **A health check** that calls `/ready`, so `docker ps` shows `unhealthy` until the index is loaded.

Build it from the **repo root** (it needs `data/` and the root requirements), then run it with your settings:

```bash
docker build -f 29_Day_Deploying_Your_RAG_App/Dockerfile -t ask-my-docs .
docker run -p 8000:8000 \
  -e ASK_MY_DOCS_TOKENS="pick-a-long-random-token:employee" \
  -e LLM_BASE_URL=http://host.docker.internal:11434/v1 \
  ask-my-docs
```

Inside a container, `localhost` is the container itself. `host.docker.internal` reaches Ollama running on your machine (Docker Desktop; on Linux add `--add-host=host.docker.internal:host-gateway`). The outputs in this lesson come from running the scripts directly; build the image and compare.

> **Documents change, images don't.** Baking the index into the image is simple: a document change means a new image, built and checked by CI. For documents that change every hour, keep the index outside the image (a volume, or a managed vector database) and update it with Day 9's `sync()`.

## CI: the checks on every pull request

[`ci/rag-checks.yml`](ci/rag-checks.yml) is a GitHub Actions workflow. On every pull request and every push to `main` it:

1. installs the packages, with the models cached between runs,
2. runs `4_release_checks.py`: quality, security and API,
3. **only if all pass**, builds the Docker image, starts it, waits for `/ready` and sends one search through it.

It's in `ci/` rather than `.github/workflows/`, so it doesn't run on this course repo. To use it in your fork:

```bash
mkdir -p .github/workflows
cp 29_Day_Deploying_Your_RAG_App/ci/rag-checks.yml .github/workflows/
```

No secrets and no LLM needed. Then protect your `main` branch so a pull request can only be merged when the checks pass. From then on, a change that makes retrieval worse, drops the access filter, or adds a document with an injection **fails the build** instead of reaching users. That's the point of everything you measured in Weeks 3 and 4.

## Before real users

Today's API is a solid base, not a finished product. Before people depend on it:

- **HTTPS** in front of it: a load balancer or reverse proxy, never plain HTTP over a network.
- **Real authentication**: your company's login (OIDC) instead of a token list, with groups from the identity provider.
- **Rate limits** per user, at the proxy or in the app: an LLM call costs money, and a loop in someone's script can make thousands.
- **Traces somewhere durable**, and readable only by the people allowed to see the documents in them (Day 28). A container's `.cache` disappears with the container.
- **Alerts** on the Day 27 signals: refusal rate, 👎 rate, p95 latency, `503`s.
- **A way back**: keep the previous image, so a bad deploy is one command to undo.

## Hands-on

From the repo root, after `pip install -r requirements.txt -r 29_Day_Deploying_Your_RAG_App/requirements.txt`:

1. **Serve it:** `python 29_Day_Deploying_Your_RAG_App/code/1_serve.py`, then open http://127.0.0.1:8000/docs and try `/search` with the token `dev-token-employee` (the **Authorize** button).
2. **The tour:** `python 29_Day_Deploying_Your_RAG_App/code/2_call_the_api.py`. With your LLM running you'll see real answers. Then stop the LLM and run it again: `/ask` returns `503`, `/search` still works.
3. **Load test:** `python 29_Day_Deploying_Your_RAG_App/code/3_load_test.py`, then the chart: `python assets/scripts/make_day29_visuals.py`
4. **Tests:** `python -m pytest 29_Day_Deploying_Your_RAG_App/code/tests -q`
5. **Release checks:** `python 29_Day_Deploying_Your_RAG_App/code/4_release_checks.py`. Then, in today's `security.py`, add `return {"access": {"$in": ["all", "hr", "engineering"]}}` to `access_filter()`, right after its docstring,, and run it again: watch it fail. Remove the line.
6. **Docker** (optional): build and run the image as shown above, and call it with `2_call_the_api.py --url http://127.0.0.1:8000`.

## 💻 Exercises: Day 29

### Level 1

1. Add a `GET /whoami` endpoint that returns the user and their groups for the token sent.
2. Make the question length limit an environment variable (`ASK_MY_DOCS_MAX_QUESTION`), and add a test that a longer question gets a `422`.
3. Run the load test with `--clients 1 16 32`. At what point do requests start failing or timing out?

### Level 2

1. **Streaming.** Add `POST /ask/stream` that sends the answer as it's generated (server-sent events), then the sources and checks at the end. What can't you check until the answer is complete, and how do you handle that in the client?
2. **Rate limits.** Allow each token 20 `/ask` requests per minute and return `429 Too Many Requests` with a `Retry-After` header after that. Write the test first.
3. **The fallback.** When `/ask` gets a `503` from the LLM, return the top sections with `"answer": null` and a message, instead of an error. Is that better for the user? Write down when it isn't.

### Level 3

1. **Faster under load.** Reduce the rerank candidates from 10 to 5, run the regression gate and the load test, and report both: how many requests per second you gained, and what it cost in quality. Would you ship it?
2. **Deploy it for real.** Push the image to a registry and run it on a cloud service that runs containers, with the tokens as secrets and an LLM provider's API. Point `2_call_the_api.py --url` at it. Write down every setting you had to change.
3. **Index outside the image.** Move the Chroma index to a volume, add an admin-only `POST /reindex` that runs `sync()` (Day 9), and make `/ready` report the documents' fingerprint so you can tell which version each container serves.

Share your solutions in [`community-solutions/day-29/<your-username>/`](../community-solutions/README.md).

## Recap

- A service must survive what a script never meets: **many users at once, failures, and strangers**. FastAPI gives you validation, documentation and testing almost for free.
- **The user comes from the token**, never from the request body, and goes straight into Day 28's access filter.
- **Liveness and readiness** are different questions: "is the process up?" and "can it answer yet?" Load once at startup, and say when you're ready.
- **Configuration from the environment**, secrets from a secret store, and a loud warning for development defaults.
- **Fail well**: a timeout on every LLM call, `503`/`502` instead of a crash, and a trace id in every response.
- **Load test** before guessing. On a laptop CPU the reranker limits throughput, and a second worker made it slower: measure on the machine you deploy to.
- **One release check command**, quality + security + tests with no LLM, run in **CI** on every pull request, decides whether a change ships. The container is built only after it passes.

🎉 **Great job!** Ask My Docs is now a service: tested, packaged, and guarded by checks that run on every change. Tomorrow is the last day: a **capstone** that puts the whole course together, and **what to learn next**.

---

<div align="center">

[← Day 28](../28_Day_RAG_Security/README.md) · [🏠 Home](../README.md) · [Day 30 →](../30_Day_Capstone_and_What_to_Learn_Next/README.md)

⭐ If this helped, star the repo so others can find it.

</div>
