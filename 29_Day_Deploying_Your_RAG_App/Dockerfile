# syntax=docker/dockerfile:1
# Ask My Docs as a container. Build from the REPO ROOT (it needs data/ and the root requirements):
#
#   docker build -f 29_Day_Deploying_Your_RAG_App/Dockerfile -t ask-my-docs .
#   docker run -p 8000:8000 -e ASK_MY_DOCS_TOKENS="change-me-please:employee" \
#              -e LLM_BASE_URL=http://host.docker.internal:11434/v1 ask-my-docs
#
# Only what's listed in Dockerfile.dockerignore goes into the image: no .env, no .cache, no .git.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    TIKTOKEN_CACHE_DIR=/app/.cache/tiktoken \
    HOST=0.0.0.0 \
    PORT=8000

# The same folder layout as the repo: config.py finds data/ and .cache/ from where it sits
WORKDIR /app
RUN useradd --create-home --uid 10001 app && mkdir -p /app/.cache && chown app /app/.cache

# Dependencies first: this layer is rebuilt only when a requirements file changes
COPY requirements.txt ./requirements.txt
COPY 29_Day_Deploying_Your_RAG_App/requirements.txt ./29_Day_Deploying_Your_RAG_App/requirements.txt
RUN pip install -r requirements.txt -r 29_Day_Deploying_Your_RAG_App/requirements.txt

COPY data ./data
COPY 29_Day_Deploying_Your_RAG_App/code ./29_Day_Deploying_Your_RAG_App/code

# Never run as root: if someone breaks in through the app, they get a user that owns only .cache
USER app

# Download the embedding and reranker models and build the index now, while building, so a new
# container is ready in seconds and needs no internet to start
RUN python 29_Day_Deploying_Your_RAG_App/code/1_serve.py --warm-up

EXPOSE 8000
# /ready answers 503 until the index is loaded: the container shows as "unhealthy" until then
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=4)"

CMD ["python", "29_Day_Deploying_Your_RAG_App/code/1_serve.py"]
