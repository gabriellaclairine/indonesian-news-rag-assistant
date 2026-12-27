"""LLM provider selection. No key means no LLM: the graph then answers in extractive mode."""
from __future__ import annotations

import os

from .config import Settings


OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
DEFAULT_LOCAL_MODEL = "qwen2.5:3b"


def _ollama_has_model(model: str) -> bool:
    """True when a local Ollama service is up and has the model pulled (short timeout, never raises)."""
    try:
        import json
        import urllib.request

        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=0.5) as r:
            names = [m["name"] for m in json.load(r).get("models", [])]
        return any(n == model or n.split(":")[0] == model for n in names)
    except Exception:
        return False


def get_llm(settings: Settings):
    provider = (settings.llm_provider or "").lower()
    if not provider:
        if os.environ.get("ANTHROPIC_API_KEY"):
            provider = "anthropic"
        elif os.environ.get("OPENAI_API_KEY"):
            provider = "openai"
        elif _ollama_has_model(settings.llm_model or DEFAULT_LOCAL_MODEL):
            provider = "ollama"
        else:
            return None
    if provider == "ollama":  # local model through Ollama's OpenAI-compatible endpoint: no key, nothing leaves the machine
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=settings.llm_model or DEFAULT_LOCAL_MODEL, temperature=0, max_tokens=400, timeout=180, base_url=f"{OLLAMA_URL}/v1", api_key="ollama")
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=settings.llm_model or "claude-haiku-5-5", temperature=0, max_tokens=600, timeout=30)
    if provider == "openai":  # any OpenAI-compatible endpoint (OpenAI, Groq, OpenRouter, Gemini compatibility layer, ...)
        from langchain_openai import ChatOpenAI

        if not settings.llm_model:
            raise RuntimeError("Set LLM_MODEL when LLM_PROVIDER=openai")
        return ChatOpenAI(model=settings.llm_model, temperature=0, max_tokens=1500, timeout=30, max_retries=1, base_url=os.environ.get("OPENAI_BASE_URL") or None, reasoning_effort=os.environ.get("LLM_REASONING_EFFORT") or None)
    raise RuntimeError(f"Unknown LLM_PROVIDER {provider!r}")
