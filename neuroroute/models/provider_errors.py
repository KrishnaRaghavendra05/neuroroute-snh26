"""Provider failure diagnostics and classification (no network; pure functions).

    from neuroroute.models.provider_errors import ProviderError, classify
    raise ProviderError(classify(status=400, body=resp_json, model=..., max_tokens=..., request_id=...))

What is captured (schemas.ProviderFailure): HTTP status, the provider's error type and code, its error message
(scrubbed of anything that looks like a credential, whitespace-collapsed, at most MAX_MESSAGE characters), the
request id from the response headers, the model and the token cap that were sent. Never captured: the API key,
any request or response header other than the request id, the prompt, the model's text or reasoning.

Categories, and whether a bounded fallback may route around them (recoverable):
  auth_permission     401/403, or an authentication/permission error type            no
  invalid_parameters  400/413/422 whose code or message names a bad parameter or      no  (never retried unchanged)
                      an exceeded context length
  unsupported_model   404 or a code/message saying the model does not exist, is      YES: one attempt on another
                      decommissioned or is not available                                   configured model
  rate_limit          429 (the provider client already retried with back-off)         no
  temporary           500/502/503/504 (already retried by the client)                 no
  timeout             the request timed out                                           no
  content_refusal     a code, type or message naming content policy, moderation       no  (a refusal is never
                      or safety                                                            routed around)
  model_tool_call     400 tool_use_failed: the MODEL emitted a native tool call       YES: one attempt on another
                      although the request offered no tools (the request itself            configured model (tools
                      was valid; e.g. a reasoning model trained with built-in tools)       are never enabled)
  unknown             anything else, including an unexplained HTTP 400                no
"""
from __future__ import annotations

import re

from neuroroute.schemas import ProviderErrorCategory, ProviderFailure

MAX_MESSAGE = 300
RE_SECRET = re.compile(r"(?:gsk|sk|pk|rk)[-_][A-Za-z0-9_\-]{8,}|Bearer\s+\S+|api[_-]?key\s*[:=]\s*\S+|"
                       r"[A-Za-z0-9_\-]{32,}", re.I)
RE_MODEL_GONE = re.compile(r"\bmodel\b.*\b(?:does not exist|not found|decommissioned|deprecated and removed|"
                           r"is not available|not supported|unknown model|no longer available)\b"
                           r"|\b(?:model_not_found|model_decommissioned|model_not_available)\b", re.I)
RE_CONTENT = re.compile(r"content[_ ]?(?:policy|filter|moderation)|moderation|safety|policy[_ ]violation|"
                        r"flagged|harmful", re.I)
RE_PARAM = re.compile(r"\b(?:invalid[_ ](?:value|parameter|type|argument)|context[_ ]length|max_tokens|"
                      r"maximum context|parameter|must be (?:a|an|less|greater|between|one of)|"
                      r"unrecognized request argument|required property|too (?:large|long))\b", re.I)
RE_TOOL_CALL = re.compile(r"\btool_use_failed\b|\bmodel called a tool\b|\btool choice is none\b", re.I)
RE_AUTH = re.compile(r"\b(?:authenticat\w*|unauthori[sz]ed|permission|forbidden|invalid api key|"
                     r"access denied)\b", re.I)


class ProviderError(RuntimeError):
    """A provider call failed. .failure carries the sanitized, classified diagnostics."""

    def __init__(self, failure: ProviderFailure):
        self.failure = failure
        where = f"HTTP {failure.http_status}" if failure.http_status else failure.category
        code = f" {failure.error_code}" if failure.error_code else ""
        super().__init__(f"{where}{code} ({failure.category}): {failure.message or 'no message'}")


def sanitize(text: str | None) -> str:
    if not text:
        return ""
    text = RE_SECRET.sub("[redacted]", str(text))
    text = re.sub(r"\s+", " ", text).strip()
    return text[:MAX_MESSAGE] + ("…" if len(text) > MAX_MESSAGE else "")


def _error_fields(body) -> tuple[str | None, str | None, str]:
    """(type, code, message) from an OpenAI-compatible error body: {"error": {"type", "code", "message"}}."""
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, str):
        return None, None, err
    if not isinstance(err, dict):
        return None, None, ""
    t, c, m = err.get("type"), err.get("code"), err.get("message")
    return (str(t) if t else None), (str(c) if c else None), (str(m) if m else "")


def category_of(status: int | None, error_type: str | None, code: str | None, message: str,
                *, timeout: bool = False) -> ProviderErrorCategory:
    tag = " ".join(x for x in (error_type, code) if x)
    if timeout:
        return "timeout"
    if status in (401, 403) or RE_AUTH.search(tag):
        return "auth_permission"
    if status == 404 or RE_MODEL_GONE.search(tag) or RE_MODEL_GONE.search(message):
        return "unsupported_model"
    if RE_CONTENT.search(tag) or RE_CONTENT.search(message):
        return "content_refusal"
    if status == 429:
        return "rate_limit"
    if status in (500, 502, 503, 504):
        return "temporary"
    if status == 400 and (RE_TOOL_CALL.search(tag) or RE_TOOL_CALL.search(message)):
        return "model_tool_call"
    if status in (400, 413, 422) and (RE_PARAM.search(tag) or RE_PARAM.search(message)):
        return "invalid_parameters"
    return "unknown"


def classify(*, status: int | None = None, body=None, model: str | None = None, max_tokens: int | None = None,
             request_id: str | None = None, timeout: bool = False, message: str | None = None) -> ProviderFailure:
    etype, code, msg = _error_fields(body)
    msg = msg or message or ""
    cat = category_of(status, etype, code, msg, timeout=timeout)
    return ProviderFailure(category=cat, http_status=status, error_type=sanitize(etype) or None,
                           error_code=sanitize(code) or None, message=sanitize(msg),
                           request_id=sanitize(request_id) or None if request_id else None, model=model,
                           max_tokens=max_tokens, recoverable=cat in ("unsupported_model", "model_tool_call"))
