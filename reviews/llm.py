"""Optional: call an AI model. Done for you; you don't have to use it.

Works with any OpenAI-compatible chat endpoint, set by three environment variables:

    LLM_BASE_URL   e.g. http://localhost:11434/v1 (Ollama, free, runs on your laptop) or your Azure endpoint
    LLM_MODEL      e.g. llama3.2:3b
    LLM_API_KEY    leave empty for Ollama

    from reviews.llm import ask
    print(ask("Reply with one word: is 'food was cold' positive or negative?"))

We score your code with our own model settings, so don't hard-code yours.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request


def _post(url: str, body: dict, headers: dict, timeout: float) -> dict:
    """POST the chat and return the reply. Newer models (e.g. GPT-5-class on Azure) refuse `temperature` 0 and
    `max_tokens`: when the model says so, ask once more without them."""
    for attempt in range(2):
        req = urllib.request.Request(url, json.dumps(body).encode(), headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace") if e.code == 400 else ""
            if attempt or not any(k in detail for k in ("temperature", "max_tokens")):
                raise
            body = {k: v for k, v in body.items() if k not in ("temperature", "max_tokens")}
    raise AssertionError("unreachable")


def ask(prompt: str, system: str = "", temperature: float = 0.0, timeout: float = 60) -> str:
    """Send one prompt and return the model's reply as text."""
    base = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    body = {"model": os.environ.get("LLM_MODEL", "llama3.2:3b"), "messages": messages, "temperature": temperature}
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("LLM_API_KEY", ""):
        headers["Authorization"] = f"Bearer {key}"
        headers["api-key"] = key   # Azure OpenAI reads this one
    return (_post(f"{base}/chat/completions", body, headers, timeout)["choices"][0]["message"]["content"] or "").strip()
