"""Minimal OpenAI-compatible chat client. Failures are raised, never papered over."""

import json
import re
import time
from typing import Any, Dict, Optional

import httpx


class LLMError(RuntimeError):
    pass


def parse_json_reply(text: str) -> Optional[Dict[str, Any]]:
    """Return the last JSON object in a model reply, or None."""
    text = re.sub(r"<thought>.*?</thought>", "", text or "", flags=re.S)
    decoder = json.JSONDecoder()
    found, position = None, 0
    while (start := text.find("{", position)) != -1:
        try:
            value, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            position = start + 1
            continue
        if isinstance(value, dict):
            found = value
        position = end
    return found


class ChatClient:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 600.0, retries: int = 4):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.retries = retries

    def __call__(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        last = ""
        for attempt in range(self.retries):
            try:
                response = httpx.post(
                    f"{self.base_url}/chat/completions", json=payload, headers=headers, timeout=self.timeout
                )
                if response.status_code == 200:
                    return response.json()["choices"][0]["message"]["content"] or ""
                last = f"HTTP {response.status_code}: {response.text[:300]}"
                if response.status_code not in (429, 500, 502, 503, 504):
                    break
            except (httpx.HTTPError, KeyError, ValueError) as error:
                last = f"{type(error).__name__}: {error}"
            time.sleep(min(90, 10 * 2**attempt))
        raise LLMError(last)
