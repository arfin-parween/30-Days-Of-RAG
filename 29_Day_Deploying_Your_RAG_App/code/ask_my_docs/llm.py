"""Talk to any OpenAI-compatible LLM: Ollama, Groq, OpenAI and others (Days 1-2, JSON mode: Day 19, images: Day 20)."""

from openai import APIConnectionError, OpenAI

from . import config

_client = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        if not config.LLM_BASE_URL:
            raise SystemExit(
                "No LLM configured. Copy .env.example to .env in the repo root "
                "and pick a provider (see Day 1 setup)."
            )
        _client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY,
                         timeout=config.LLM_TIMEOUT, max_retries=config.LLM_MAX_RETRIES)
    return _client


def ask_with_usage(prompt: str, system: str | None = None, temperature: float = 0.0,
                   response_format: dict | None = None, images=None) -> tuple[str, dict]:
    """Send one prompt; return (answer, usage). usage is empty if the provider doesn't report it.

    response_format={"type": "json_object"} asks the provider for JSON mode (Day 19), if it has one.
    images: image files to send with the prompt (Day 20). Needs a vision model, such as
    llama3.2-vision or qwen2.5vl in Ollama, or gpt-4o-mini.
    """
    messages = [{"role": "system", "content": system}] if system else []
    if images:
        from .images import data_url

        content = [{"type": "text", "text": prompt}]
        content += [{"type": "image_url", "image_url": {"url": data_url(path)}} for path in images]
        messages.append({"role": "user", "content": content})
    else:
        messages.append({"role": "user", "content": prompt})
    extra = {"response_format": response_format} if response_format else {}
    try:
        response = get_client().chat.completions.create(
            model=config.LLM_MODEL, messages=messages, temperature=temperature, **extra
        )
    except APIConnectionError:
        raise SystemExit(
            f"Could not reach {config.LLM_BASE_URL}. "
            "If you use Ollama, make sure it is running (`ollama serve`)."
        )
    usage = {}
    if response.usage:
        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
        }
    return (response.choices[0].message.content or "").strip(), usage
