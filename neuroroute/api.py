"""FastAPI entry point.  Run: uvicorn neuroroute.api:app --reload

POST /ask   adaptive: estimate -> route -> execute (retriever + calculator + optional
            red/blue vision tool on an attached PNG + optional half-loudness
            audio tool on an attached WAV + a biography reference lookup and
            source-backed verification for "Who is <name>?"-style questions) -> Trace
POST /tier  explicit: call one chosen tier directly (no routing)
GET  /health
"""
from __future__ import annotations

import os
from collections.abc import Callable
from functools import lru_cache
from typing import get_args

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, StrictStr, field_validator

from neuroroute.drafter import DEFAULT_MEDIUM_DRAFTER, MEDIUM_DRAFTER_ENV, apply_medium_drafter
from neuroroute.estimator import estimate
from neuroroute.executor import ReferenceLookup, Retriever, execute
from neuroroute.models.gateway import Gateway, default_gateway
from neuroroute.router import DEFAULT_ANSWER_LENGTH, DEFAULT_TRUNCATION_RETRY, route
from neuroroute.schemas import AnswerLength, MediumDrafter, ModelResult, Passage, Tier, Trace, TruncationRetry
from neuroroute.tools import audio, references, vision
from neuroroute.tools.calculator import calculate
from neuroroute.tools.retrieval import LocalRetriever

app = FastAPI(title="NeuroRoute")


@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, exc: RequestValidationError):
    """/ask 422s name the field and the problem but never echo submitted values
    (the default handler copies the input, which may hold an image). Other
    routes keep FastAPI's default response."""
    if request.url.path != "/ask":
        return await request_validation_exception_handler(request, exc)
    errors = [{"loc": list(e.get("loc", ())), "type": e.get("type"), "msg": e.get("msg")} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})

# Shared, stateless handlers. Without an attachment the vision/audio tools report
# the missing image or audio (the step fails before any model call); /ask swaps in
# handlers bound to the request's own attachment bytes.
TOOLS = {"calculator": calculate, vision.TOOL_NAME: vision.missing_image, audio.TOOL_NAME: audio.missing_audio}

MISSING_KEY = (
    "Set GROQ_API_KEY in the environment or in the repository-root .env file "
    "beside requirements.txt, then restart the server."
)


# ---- dependencies (overridable in tests) ----------------------------------------------

@lru_cache(maxsize=1)
def _live_gateway() -> Gateway:
    return default_gateway()  # cached on success only; a failure is retried next request


def live_gateway() -> Gateway:
    try:
        return _live_gateway()
    except RuntimeError as e:
        if "GROQ_API_KEY" in str(e):
            raise HTTPException(status_code=503, detail=MISSING_KEY) from None
        raise


def get_gateway_provider() -> Callable[[], Gateway]:
    """Returns a function, not a Gateway: FastAPI runs dependencies before body
    validation, and an invalid body must get 422 even when no key is set."""
    return live_gateway


@lru_cache(maxsize=1)
def _corpus() -> LocalRetriever:
    return LocalRetriever()  # loaded once, shared read-only across requests


def _retrieve(query: str) -> Passage:
    return _corpus().retrieve(query)  # a corpus error becomes a failed retrieval step


def get_retriever() -> Retriever:
    return _retrieve


TRUNCATION_RETRY_ENV = "NR_TRUNCATION_RETRY"  # EXPERIMENTAL: escalate (default) | same_model_larger_cap


def get_truncation_retry() -> TruncationRetry:
    """Policy after a first answer cut off at its cap. Read per request from the
    NR_TRUNCATION_RETRY environment variable; unset = the original "escalate" policy."""
    value = os.getenv(TRUNCATION_RETRY_ENV, "").strip() or DEFAULT_TRUNCATION_RETRY
    if value not in get_args(TruncationRetry):
        raise HTTPException(status_code=500, detail=f"{TRUNCATION_RETRY_ENV} must be one of "
                                                    f"{', '.join(get_args(TruncationRetry))}")
    return value


def get_medium_drafter() -> MediumDrafter:
    """Which model drafts an eligible Auto medium route (neuroroute.drafter). Read per request
    from the NR_MEDIUM_DRAFTER environment variable; unset = "medium" (the routed tier)."""
    value = os.getenv(MEDIUM_DRAFTER_ENV, "").strip() or DEFAULT_MEDIUM_DRAFTER
    if value not in get_args(MediumDrafter):
        raise HTTPException(status_code=500, detail=f"{MEDIUM_DRAFTER_ENV} must be one of "
                                                    f"{', '.join(get_args(MediumDrafter))}")
    return value


def get_references() -> ReferenceLookup:
    """Biography reference lookup (data/references/people.json, loaded once on first use)."""
    return references.lookup


# ---- request models ------------------------------------------------------------------

class AskRequest(BaseModel):
    """The question, plus an optional image or audio clip and an answer length
    (brief | auto | detailed, default auto). Routing is NeuroRoute's job; use
    /tier to force a model.

    image: base64 PNG (plain or "data:image/png;base64,..."), at most
    vision.MAX_IMAGE_BYTES decoded bytes and vision.MAX_PIXELS pixels.
    audio: base64 WAV (plain or "data:audio/wav;base64,..."): mono, 16-bit PCM,
    at least 2 frames, at most audio.MAX_AUDIO_BYTES bytes and audio.MAX_FRAMES
    frames. Both are checked by the handler (not here) so that a 422 never echoes
    the attachment back."""

    model_config = ConfigDict(extra="forbid")
    query: StrictStr
    image: StrictStr | None = None
    audio: StrictStr | None = None
    # brief | auto | detailed. Sizes the answer calls' output cap (router.answer_cap);
    # never changes the model tier or the tools. Anything else is a 422 before any call.
    answer_length: AnswerLength = DEFAULT_ANSWER_LENGTH

    @field_validator("query")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be blank")
        return v


class AskTier(BaseModel):
    query: str
    tier: Tier = "small"


# ---- endpoints -------------------------------------------------------------------------

@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.post("/ask", response_model=Trace)
def ask(
    req: AskRequest,
    gateway: Callable[[], Gateway] = Depends(get_gateway_provider),
    retriever: Retriever = Depends(get_retriever),
    reference_lookup: ReferenceLookup = Depends(get_references),
    truncation_retry: TruncationRetry = Depends(get_truncation_retry),
    medium_drafter: MediumDrafter = Depends(get_medium_drafter),
) -> Trace:
    """Adaptive route. Always HTTP 200 with the trace once execution ran; the
    outcome is trace.status (complete | needs_escalation | awaiting_verification
    | failed | budget_exhausted) and trace.assessment explains the decision.
    A malformed, oversized or unsupported image or audio attachment is a 422
    before any provider call."""
    png = wav = None
    if req.image is not None:
        try:
            png = vision.decode_png(req.image)
        except vision.ImageError as e:  # our own message: the image data is never echoed
            raise HTTPException(status_code=422, detail=f"image: {e}") from None
    if req.audio is not None:
        try:
            wav = audio.decode_wav(req.audio)
        except audio.AudioError as e:  # our own message: the audio data is never echoed
            raise HTTPException(status_code=422, detail=f"audio: {e}") from None
    gw = gateway()  # 503 here if the live key is missing (after body validation)
    est = estimate(req.query, has_image=png is not None, has_audio=wav is not None)
    # Router plan, then the (opt-in) price-based drafter, which needs the resolved tier prices.
    plan = apply_medium_drafter(route(est, req.answer_length, truncation_retry), medium_drafter, gw.spec)
    # Request-local tool table: this request's attachment bytes never reach another request.
    tools = dict(TOOLS)
    if png is not None:
        tools[vision.TOOL_NAME] = vision.image_handler(png)
    if wav is not None:
        tools[audio.TOOL_NAME] = audio.audio_handler(wav)
    return execute(gw, req.query, plan, retriever=retriever, tools=tools, estimate=est, references=reference_lookup)


@app.post("/tier", response_model=ModelResult)
def ask_tier(req: AskTier, gateway: Callable[[], Gateway] = Depends(get_gateway_provider)) -> ModelResult:
    """Explicitly call one tier, bypassing the router."""
    return gateway().generate(req.tier, req.query)
