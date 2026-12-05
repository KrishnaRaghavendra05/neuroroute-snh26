"""Offline scripted model provider for the benchmark and the dashboard demo.

Never used by POST /ask. Every reply, token count and therefore cost it
produces is FIXTURE data. It builds replies only from the prompt (and an
optional table of canned replies supplied by the caller); it never reads the
evaluation dataset, answer keys, aliases or checks.
"""
from __future__ import annotations

import re

from neuroroute.config import Settings
from neuroroute.models.gateway import ProviderReply


def vision_reply(red: int, blue: int, result: str) -> str:
    """FIXTURE answer that restates the vision tool's measured counts."""
    if result == "red":
        return f"Red covers more of the image ({red} red vs {blue} blue pixels)."
    if result == "blue":
        return f"Blue covers more of the image ({blue} blue vs {red} red pixels)."
    if result == "tie":
        return f"It is a tie: red and blue each cover {red} pixels."
    return "Neither: the image has no red or blue pixels under the counting rule."


def audio_reply(rms1: str, rms2: str, result: str) -> str:
    """FIXTURE answer in the audio answer convention, restating the measured RMS."""
    return f"Louder half: {result} (first-half RMS {rms1}, second-half RMS {rms2})."


class OfflineFixtureProvider:
    """Deterministic FIXTURE replies built only from the prompt.

    * verifier prompts -> a 'supported' verdict;
    * a question listed in `canned` (exact text, primary prompt only) -> that reply;
    * a red/blue vision tool result in the prompt -> restates the measured winner
      and counts (every tier);
    * an audio half-level result in the prompt -> "Louder half: <result>" with the
      measured RMS values (every tier);
    * a calculator result in the prompt -> the large and medium tiers restate it,
      the small tier's first draft is off by one (a simulated weak-model slip),
      and a regeneration prompt restates it correctly;
    * a source passage without a tool result -> its first sentence, cited;
    * anything else -> a non-answer.
    Token counts are whitespace word counts (fixture usage, not measured)."""

    def __init__(self, settings: Settings, canned: dict[str, str] | None = None):
        self.small = settings.tiers["small"].model
        self.canned = dict(canned or {})
        self.calls: list[str] = []

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls.append(model)
        system, prompt = messages[0].content, messages[-1].content
        question = prompt.split("\n", 1)[0].removeprefix("Question: ")
        if system.startswith("You check another model's draft"):
            text = '{"verdict": "supported", "reason": "offline fixture verdict"}'
        elif question in self.canned and "Rejected earlier draft" not in prompt:
            text = self.canned[question]
        elif m := re.search(r"\[Tool result: vision_red_blue\]\nred pixels: (\d+); blue pixels: (\d+);"
                            r"[^\n]*result: (red|blue|tie|none)", prompt):
            text = vision_reply(int(m.group(1)), int(m.group(2)), m.group(3))
        elif m := re.search(r"\[Tool result: audio_half_levels\]\n[^\n]*first-half RMS: ([\d.]+); "
                            r"second-half RMS: ([\d.]+)[^\n]*result: (first|second|equal|silent)", prompt):
            text = audio_reply(m.group(1), m.group(2), m.group(3))
        elif m := re.search(r"\[Tool result: calculator\]\n[^\n]*?[=≈] (\$?)([\d,]+(?:\.\d+)?)", prompt):
            sign, value = m.group(1), m.group(2).replace(",", "")
            if model == self.small and "Rejected earlier draft" not in prompt:
                value = str(int(value) + 1) if value.isdigit() else value + "1"
            text = f"The answer is {sign}{value}."
        elif m := re.search(r"\[Source: ([^\]]+)\]\n[^\n]*\n*([^\n]+)", prompt):
            first = re.split(r"(?<=[.!?])\s", m.group(2).strip(), maxsplit=1)[0]
            text = f"{first} ({m.group(1)})"
        else:
            text = "[offline fixture] No live model is available to answer this."
        return ProviderReply(text, len(prompt.split()), len(text.split()))
