"""Groq provider via its OpenAI-compatible chat completions endpoint."""
from __future__ import annotations

import time

import httpx

from neuroroute.config import Settings
from neuroroute.models.gateway import ProviderReply
from neuroroute.models.provider_errors import ProviderError, classify
from neuroroute.schemas import Message

# Response headers that may carry the provider's request id (kept for diagnostics; no other header is read).
REQUEST_ID_HEADERS = ("x-request-id", "x-groq-request-id")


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
            try:
                resp = self.client.post("/chat/completions", json=body)
            except httpx.TimeoutException:
                raise ProviderError(classify(timeout=True, model=model, max_tokens=max_tokens,
                                             message="the request timed out")) from None
            # retry on rate limit / transient server errors (an identical request is valid there)
            if resp.status_code in (429, 500, 502, 503) and attempt < self.max_retries:
                wait = float(resp.headers.get("retry-after", 1 + attempt))
                time.sleep(min(wait, 10))
                continue
            if resp.status_code >= 400:
                # Never retried unchanged: classified with the provider's own error fields, sanitized.
                raise ProviderError(failure_from_response(resp, model, max_tokens))
            data = resp.json()
            usage = data.get("usage")
            usage = usage if isinstance(usage, dict) else {}
            choice = data["choices"][0]
            finish = choice.get("finish_reason")
            # Reasoning models report their hidden reasoning as a COUNT (part of completion_tokens). Only the
            # count is read; any reasoning text in the message is ignored and never stored.
            details = usage.get("completion_tokens_details")
            reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
            return ProviderReply(
                text=choice["message"].get("content") or "",
                # None = not supplied (absent or null): never turned into an explicit 0
                input_tokens=usage.get("prompt_tokens"),
                output_tokens=usage.get("completion_tokens"),
                # "length" = generation stopped at max_tokens; None = not reported
                finish_reason=finish if isinstance(finish, str) and finish else None,
                reasoning_tokens=reasoning if isinstance(reasoning, int) else None,
            )
        raise RuntimeError("unreachable")


def failure_from_response(resp: httpx.Response, model: str, max_tokens: int):
    """Diagnostics for an error response: status, error type/code/message and the request id only."""
    try:
        body = resp.json()
    except ValueError:
        body = None
    rid = next((resp.headers.get(h) for h in REQUEST_ID_HEADERS if resp.headers.get(h)), None)
    return classify(status=resp.status_code, body=body, model=model, max_tokens=max_tokens, request_id=rid,
                    message=None if body is not None else (resp.reason_phrase or ""))
