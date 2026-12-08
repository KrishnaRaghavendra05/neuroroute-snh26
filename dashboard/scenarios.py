"""Offline pathway scenarios for the route explorer: the real NeuroRoute pipeline with scripted model replies.

    trace = run(SCENARIOS["retry"])      # a serialized Trace dict, built offline in milliseconds

Each scenario runs exactly the POST /ask steps (estimate -> plan_request under the scenario's policies ->
execute, with the API's tools and reference lookup); only the model provider is replaced. Model replies,
token counts and therefore costs are scripted FIXTURE data, and latencies measure local code only. No API key,
server or network is used, and nothing here reads the evaluation set or answer keys.
"""
from __future__ import annotations

import io
import json
import struct
import sys
import wave
import zlib
from dataclasses import dataclass, field
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if sys.path[:1] != [_ROOT]:  # the repo's neuroroute package first, whatever directory Streamlit started in
    sys.path[:] = [_ROOT] + [p for p in sys.path if p != _ROOT]

from neuroroute.api import TOOLS, get_references, get_retriever  # noqa: E402
from neuroroute.config import Settings  # noqa: E402
from neuroroute.estimator import estimate  # noqa: E402
from neuroroute.executor import execute  # noqa: E402
from neuroroute.factcheck import INDEPENDENT_PARTS_SYSTEM, INDEPENDENT_SYSTEM  # noqa: E402
from neuroroute.fixtures import OfflineFixtureProvider  # noqa: E402
from neuroroute.models.gateway import Gateway, ProviderReply  # noqa: E402
from neuroroute.planning import Policies  # noqa: E402
from neuroroute.tools import audio, vision  # noqa: E402

SETTINGS = Settings(groq_api_key="offline-fixture")
STANDARD = Policies()  # production defaults
OPTIMIZED = Policies("same_model_larger_cap", "price_dominant", "adaptive_first_call")
RELIABLE = Policies("same_model_larger_cap", "price_dominant", "adaptive_first_call", "knowledge_checks",
                    "deterministic")
PROFILE_NAMES = {id(STANDARD): "standard", id(OPTIMIZED): "optimized", id(RELIABLE): "reliable"}


@dataclass(frozen=True)
class Reply:
    """One scripted answer-call reply (FIXTURE). finish="length" simulates a cut-off at the cap."""
    text: str
    output_tokens: int | None = None
    finish: str | None = "stop"
    reasoning: int | None = None


@dataclass(frozen=True)
class Scenario:
    key: str
    title: str
    blurb: str
    question: str
    policies: Policies
    answers: tuple[Reply, ...] = ()          # answer calls, in order; past the end the generic fixture rule applies
    independent: str | None = None          # the independent checker's JSON reply, when the plan asks for one
    image: tuple[int, int] | None = None     # (red, blue) pixel counts of a generated PNG
    audio: tuple[int, int] | None = None     # (first-half, second-half) amplitude of a generated WAV
    expect: tuple[str, ...] = field(default=())  # node types this scenario is meant to show (tests check them)

    @property
    def profile(self) -> str:
        return PROFILE_NAMES.get(id(self.policies), "custom")


class ScriptedProvider(OfflineFixtureProvider):
    """Scripted FIXTURE replies: answer calls take `answers` in order; the independent checker gets `independent`;
    anything else falls back to the generic offline fixture rules (verifier verdicts, tool restatements)."""

    def __init__(self, sc: Scenario):
        super().__init__(SETTINGS)
        self.sc, self.answer_i = sc, 0

    def complete(self, model, messages, *, max_tokens, temperature):
        system = messages[0].content
        if system in (INDEPENDENT_SYSTEM, INDEPENDENT_PARTS_SYSTEM) and self.sc.independent is not None:
            self.calls.append(model)
            prompt = messages[-1].content
            return ProviderReply(self.sc.independent, len(prompt.split()), len(self.sc.independent.split()), "stop")
        if not system.startswith("You check another model's draft") and self.answer_i < len(self.sc.answers):
            r = self.sc.answers[self.answer_i]
            self.answer_i += 1
            self.calls.append(model)
            out = r.output_tokens if r.output_tokens is not None else len(r.text.split())
            if r.finish == "length":
                out = max_tokens  # a cut-off reply used its whole cap
            return ProviderReply(r.text, len(messages[-1].content.split()), out, r.finish, r.reasoning)
        return super().complete(model, messages, max_tokens=max_tokens, temperature=temperature)


def _png(red: int, blue: int) -> bytes:
    """A 1-pixel-high RGBA PNG with `red` red then `blue` blue pixels (stdlib only)."""
    w = red + blue
    row = b"\x00" + bytes([255, 0, 0, 255]) * red + bytes([0, 0, 255, 255]) * blue

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, 1, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(row)) + chunk(b"IEND", b""))


def _wav(first: int, second: int, n: int = 400) -> bytes:
    samples = [first, -first] * (n // 2) + [second, -second] * (n // 2)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


def _ind(answer: str, certain: bool = True) -> str:
    return json.dumps({"answer": answer, "certain": certain})


SCENARIOS: dict[str, Scenario] = {s.key: s for s in (
    Scenario("direct", "Direct model answer", "One small-model call, accepted by the confidence check.",
             "Who painted the Mona Lisa?", STANDARD,
             answers=(Reply("Leonardo da Vinci painted the Mona Lisa."),),
             expect=("model_small", "confidence_check", "released_answer")),
    Scenario("reference", "Zero-call trusted reference", "Answered from the bundled PubChem element table: "
             "no model call, no tokens, no cost.", "Which element has the symbol Fe?", RELIABLE,
             expect=("trusted_reference", "deterministic_completion", "released_answer")),
    Scenario("arithmetic", "Arithmetic", "The calculator computes it and a deterministic check confirms it; "
             "the planned model call is skipped.", "What is 2359 * 47?", RELIABLE,
             expect=("calculator", "deterministic_completion", "released_answer")),
    Scenario("handbook", "Handbook retrieval + calculation", "A local handbook passage plus the calculator, "
             "then one small-model answer that cites the source.",
             "According to the campus handbook, what is the total standard double-room dorm fee for three semesters?",
             STANDARD, answers=(Reply("The total standard double-room fee for three semesters is $4,350 "
                                      "(3 x $1,450 per semester) [housing.md#dorm-fees]."),),
             expect=("handbook_retrieval", "calculator", "model_small", "released_answer")),
    Scenario("crosscheck", "Independent cross-check", "No local source covers it, so a second, larger model "
             "answers independently (it never sees the draft); the two agree.",
             "Who painted the Mona Lisa?", RELIABLE,
             answers=(Reply("Leonardo da Vinci painted the Mona Lisa."),), independent=_ind("Leonardo da Vinci"),
             expect=("model_small", "independent_check", "confidence_check", "released_answer")),
    Scenario("retry", "Same-model retry after truncation", "The first answer spends its 128-token cap (mostly "
             "on reasoning) and is cut off; the same model is called once more with a 512-token cap. A retry, "
             "not an escalation.", "What is the capital of Australia?", OPTIMIZED,
             answers=(Reply("The capital of Australia is", finish="length", reasoning=121),
                      Reply("The capital of Australia is Canberra.", output_tokens=188, reasoning=181)),
             expect=("model_small", "retry_same_model", "released_answer")),
    Scenario("escalation", "Stronger-model escalation", "The small model's draft disagrees with the calculator, "
             "the check rejects it, and the medium tier answers instead.", "What is 2359 * 47?", STANDARD,
             expect=("calculator", "model_small", "escalation_stronger_model", "released_answer")),
    Scenario("clarification", "Clarification", "\"Tons\" is ambiguous (short or metric), so NeuroRoute asks "
             "instead of guessing. No model call.", "Convert 2 tons to pounds", RELIABLE,
             expect=("trusted_reference", "clarification")),
    Scenario("withhold", "Safe withholding", "The independent answer contradicts the draft and no source can "
             "settle it, so the draft is withheld rather than released.",
             "Who was the first person to reach the South Pole?", RELIABLE,
             answers=(Reply("Robert Falcon Scott was the first person to reach the South Pole."),),
             independent=_ind("Roald Amundsen"),
             expect=("model_small", "independent_check", "withheld_answer")),
    Scenario("compound", "Compound question: per-part coverage", "Two parts, two kinds of evidence: a trusted "
             "record backs the first part, an independent second model backs the second. Each part is shown "
             "with what backs it.", "What is the atomic number of iron, and who painted the Mona Lisa?", RELIABLE,
             answers=(Reply("Iron has atomic number 26, and Leonardo da Vinci painted the Mona Lisa."),),
             independent=json.dumps({"answers": [{"answer": "Leonardo da Vinci", "certain": True}]}),
             expect=("trusted_reference", "model_small", "independent_check", "released_answer")),
    Scenario("vision", "Vision", "A deterministic pixel count on the attached image, then one model answer "
             "that restates the measured counts.", "Which color covers more of this image, red or blue?",
             STANDARD, image=(6, 3), expect=("vision", "released_answer")),
    Scenario("audio", "Audio", "A deterministic loudness measurement of each half of the attached recording, "
             "then one model answer that restates it.", "Which half of this recording is louder?", STANDARD,
             audio=(200, 4000), expect=("audio", "released_answer")),
)}


def run(sc: Scenario) -> dict:
    """The scenario's serialized trace (the same JSON shape POST /ask returns)."""
    provider = ScriptedProvider(sc)
    gw = Gateway(provider, SETTINGS)
    from neuroroute.planning import plan_request  # noqa: PLC0415 (kept beside its only use)
    est = estimate(sc.question, has_image=sc.image is not None, has_audio=sc.audio is not None)
    plan = plan_request(est, "auto", gw.spec, sc.policies)
    tools = dict(TOOLS)
    if sc.image is not None:
        tools[vision.TOOL_NAME] = vision.image_handler(_png(*sc.image))
    if sc.audio is not None:
        tools[audio.TOOL_NAME] = audio.audio_handler(_wav(*sc.audio))
    trace = execute(gw, sc.question, plan, retriever=get_retriever(), tools=tools, estimate=est,
                    references=get_references())
    return json.loads(trace.model_dump_json())
