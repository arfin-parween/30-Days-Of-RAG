"""A tiny helper so every script talks to the same LLM.

It reads your provider from the .env file at the repo root. Ollama, Groq and
OpenAI all speak the same OpenAI-compatible API, so one client works for all.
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


def ask(prompt: str, system: str | None = None, temperature: float = 0.0) -> str:
    """Send one prompt to the LLM and return its text answer."""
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
    return response.choices[0].message.content.strip()
