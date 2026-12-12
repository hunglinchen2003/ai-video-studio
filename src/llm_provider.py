import re
from typing import Any, Dict, List, Optional

import ollama
import requests

from config import get_ollama_base_url, get_ollama_model

_selected_model: Optional[str] = None
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _client(base_url: Optional[str] = None) -> ollama.Client:
    return ollama.Client(host=(base_url or get_ollama_base_url()))


def strip_thinking(text: str) -> str:
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[-1]
    return cleaned.strip()


def health_check(base_url: Optional[str] = None) -> Dict[str, Any]:
    url = (base_url or get_ollama_base_url()).rstrip("/")
    try:
        r = requests.get(f"{url}/api/tags", timeout=5)
        r.raise_for_status()
        data = r.json()
        models = sorted(m.get("name", "") for m in data.get("models", []) if m.get("name"))
        return {"ok": True, "url": url, "models": models, "count": len(models)}
    except Exception as e:
        return {"ok": False, "url": url, "models": [], "count": 0, "error": str(e)}


def list_models(base_url: Optional[str] = None) -> List[str]:
    """Lists all models available on the local Ollama server."""
    response = _client(base_url).list()
    return sorted(m.model for m in response.models)


def select_model(model: str) -> None:
    """Sets the model to use for all subsequent generate_text calls."""
    global _selected_model
    _selected_model = model


def get_active_model() -> Optional[str]:
    """Returns the currently selected model, or configured default."""
    return _selected_model or get_ollama_model() or None


def generate_text(
    prompt: str,
    model_name: Optional[str] = None,
    base_url: Optional[str] = None,
    system_prompt: Optional[str] = None,
    disable_thinking: bool = True,
) -> str:
    """Generates text using the Ollama server, stripping thinking traces."""
    model = model_name or _selected_model or get_ollama_model()
    if not model:
        raise RuntimeError(
            "No Ollama model selected. Call select_model() first or set ollama_model in config.json."
        )

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    client = _client(base_url)
    kwargs: Dict[str, Any] = {"model": model, "messages": messages}
    if disable_thinking:
        kwargs["think"] = False

    try:
        response = client.chat(**kwargs)
    except Exception:
        # Fallback if the model or Ollama version does not support `think` parameter
        kwargs.pop("think", None)
        response = client.chat(**kwargs)

    content = response["message"]["content"]
    return strip_thinking(content)
