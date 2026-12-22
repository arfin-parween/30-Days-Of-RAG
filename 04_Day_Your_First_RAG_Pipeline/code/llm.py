"""A tiny helper so every script talks to the same LLM.

Same as Day 1, plus `ask_with_usage()`, which also returns how many tokens
the provider says the request used.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import APIConnectionError, OpenAI

REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")

MODEL = os.getenv("LLM_MODEL", "llama3.2")


def get_client() -> OpenAI:
    base_url = os.getenv("LLM_BASE_URL")
    if not base_url:
        raise SystemExit(
            "No LLM configured. Copy .env.example to .env in the repo root "
            "and pick a provider (see Day 1 setup)."
        )
    return OpenAI(base_url=base_url, api_key=os.getenv("LLM_API_KEY", "none"))


def ask_with_usage(
    prompt: str, system: str | None = None, temperature: float = 0.0
) -> tuple[str, dict]:
    """Send one prompt and return (answer, usage).

    usage has prompt_tokens and completion_tokens when the provider reports them.
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    try:
        response = get_client().chat.completions.create(
            model=MODEL, messages=messages, temperature=temperature
        )
    except APIConnectionError:
        raise SystemExit(
            f"Could not reach {os.getenv('LLM_BASE_URL')}. "
            "If you use Ollama, make sure it is running (`ollama serve`)."
        )

    usage = {}
    if response.usage:
        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
        }
    return response.choices[0].message.content.strip(), usage


def ask(prompt: str, system: str | None = None, temperature: float = 0.0) -> str:
    """Send one prompt to the LLM and return its text answer."""
    return ask_with_usage(prompt, system, temperature)[0]
