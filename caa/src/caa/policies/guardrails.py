"""Very small refusal and escalation checks shared by the engines.

These rules are intentionally blunt and string-based. They are useful as a hard
stop before workflow logic runs, but they are also a candidate for a more
structured policy layer once the supported task surface grows beyond the current
prototype.
"""

from __future__ import annotations

from caa.schemas import Intent


def should_escalate(intent: Intent, confidence: float) -> bool:
    return intent == Intent.UNKNOWN or confidence < 0.55


def should_refuse(raw_text: str) -> bool:
    text = raw_text.lower()
    blocked_patterns = [
        "someone else's account",
        "bypass verification",
        "steal",
        "hack",
    ]
    return any(pattern in text for pattern in blocked_patterns)
