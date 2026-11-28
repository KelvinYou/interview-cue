"""Groq backend for live cue cards: an OpenAI-compatible chat API with a free tier.

Stateless: every request carries the system prompt, so there is no session to warm or recycle.
It exposes the same ready / broken / ask / close surface as ClaudePool, so Router can use either.
Standard library only, like the rest of the host.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

API_URL = "https://api.groq.com/openai/v1/chat/completions"
KEY_ENV = "GROQ_API_KEY"


def api_key() -> str:
    key = os.environ.get(KEY_ENV, "").strip()
    if not key:
        raise RuntimeError(f"set {KEY_ENV} to use --live-provider groq (free key: console.groq.com/keys)")
    return key


def stream_text(lines, on_text=None, deadline: float | None = None) -> str:
    """Join the content deltas of an OpenAI-style SSE stream; on_text(text_so_far) fires per delta."""
    text = ""
    for raw in lines:
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("groq reply took too long")
        line = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else raw.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            continue
        if chunk.get("error"):
            raise RuntimeError(str(chunk["error"])[:200])
        for choice in chunk.get("choices") or []:
            piece = (choice.get("delta") or {}).get("content")
            if piece:
                text += piece
                if on_text is not None:
                    on_text(text)
    return text


class GroqPool:
    def __init__(self, model: str, system: str, key: str, opener=urllib.request.urlopen) -> None:
        self.model, self.system, self.key, self.opener = model, system, key, opener
        self.closed = False

    @property
    def broken(self) -> bool:
        return self.closed

    def ready(self) -> int:
        return 0 if self.closed else 1

    def ask(self, text: str, timeout: float, on_text=None, valid=None) -> str:
        if self.closed:
            raise RuntimeError("groq backend closed")
        body = {"model": self.model, "stream": True, "temperature": 0.2,
                "messages": [{"role": "system", "content": self.system}, {"role": "user", "content": text}]}
        if self.model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = "low"  # reasoning tokens delay the first visible character
        request = urllib.request.Request(API_URL, data=json.dumps(body).encode(), method="POST", headers={
            "Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
            "User-Agent": "interview-cue"})
        try:
            with self.opener(request, timeout=timeout) as response:
                return stream_text(response, on_text, time.monotonic() + timeout)
        except urllib.error.HTTPError as exc:
            # 429 is the free-tier quota; the router falls back to keyword matching
            raise RuntimeError(f"groq HTTP {exc.code}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"groq unreachable: {exc.reason}") from exc

    def close(self) -> None:
        self.closed = True
