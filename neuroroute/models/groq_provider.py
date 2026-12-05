"""Groq provider via its OpenAI-compatible chat completions endpoint."""
from __future__ import annotations

import time

import httpx

from neuroroute.config import Settings
from neuroroute.models.gateway import ProviderReply
from neuroroute.schemas import Message


class GroqProvider:
    def __init__(self, settings: Settings, max_retries: int = 2):
        if not settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY missing. Copy .env.example to .env and set it.")
        self.max_retries = max_retries
        self.client = httpx.Client(
            base_url=settings.groq_base_url,
            headers={"Authorization": f"Bearer {settings.groq_api_key}"},
            timeout=settings.timeout_s,
        )

    def complete(
        self, model: str, messages: list[Message], *, max_tokens: int, temperature: float
    ) -> ProviderReply:
        body = {
            "model": model,
            "messages": [m.model_dump() for m in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        for attempt in range(self.max_retries + 1):
            resp = self.client.post("/chat/completions", json=body)
            # retry on rate limit / transient server errors
            if resp.status_code in (429, 500, 502, 503) and attempt < self.max_retries:
                wait = float(resp.headers.get("retry-after", 1 + attempt))
                time.sleep(min(wait, 10))
                continue
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage")
            usage = usage if isinstance(usage, dict) else {}
            choice = data["choices"][0]
            finish = choice.get("finish_reason")
            return ProviderReply(
                text=choice["message"].get("content") or "",
                # None = not supplied (absent or null): never turned into an explicit 0
                input_tokens=usage.get("prompt_tokens"),
                output_tokens=usage.get("completion_tokens"),
                # "length" = generation stopped at max_tokens; None = not reported
                finish_reason=finish if isinstance(finish, str) and finish else None,
            )
        raise RuntimeError("unreachable")
