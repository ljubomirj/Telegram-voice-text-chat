from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from caa.schemas import ContentItem, Intent, SupportResponse, WorkflowStatus
from caa.speech import SynthesisResult
from caa.telegram_bot import _reply_response


@dataclass
class _FakeMessage:
    text_calls: list[str]
    voice_calls: list[tuple[object]]

    def __init__(self) -> None:
        self.text_calls = []
        self.voice_calls = []

    async def reply_text(self, text: str) -> None:
        self.text_calls.append(text)

    async def reply_voice(self, voice: object) -> None:
        self.voice_calls.append((voice,))


class _FakeTtsProvider:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def is_available(self) -> bool:
        return True

    def synthesize_text(self, text: str, *, locale: str) -> SynthesisResult:
        self.calls.append((text, locale))
        return SynthesisResult(
            audio_bytes=b"voice-bytes",
            mime_type="audio/mpeg",
            file_name="reply.mp3",
            metadata={"provider": "fake"},
        )


class _FailingTtsProvider:
    def is_available(self) -> bool:
        return True

    def synthesize_text(self, text: str, *, locale: str) -> SynthesisResult:
        del text, locale
        raise RuntimeError("boom")


def _response() -> SupportResponse:
    return SupportResponse(
        status=WorkflowStatus.COMPLETED,
        message="Done.",
        intent=Intent.GENERAL_INFO,
        locale="en",
        items=[ContentItem(type="text", text="Done.", languages=["en"])],
    )


def test_reply_response_uses_tts_for_voice_origin_turns() -> None:
    message = _FakeMessage()
    tts = _FakeTtsProvider()
    asyncio.run(
        _reply_response(
            cast(Any, message),
            _response(),
            source_content_type="voice",
            text_to_speech=tts,
            default_locale="en",
            locales_path=Path("."),
        )
    )
    assert message.text_calls == ["Done."]
    assert len(message.voice_calls) == 1
    assert tts.calls == [("Done.", "en")]


def test_reply_response_skips_tts_for_text_origin_turns() -> None:
    message = _FakeMessage()
    tts = _FakeTtsProvider()
    asyncio.run(
        _reply_response(
            cast(Any, message),
            _response(),
            source_content_type="text",
            text_to_speech=tts,
            default_locale="en",
            locales_path=Path("."),
        )
    )
    assert message.text_calls == ["Done."]
    assert message.voice_calls == []
    assert tts.calls == []


def test_reply_response_reports_tts_failure_for_voice_origin_turns() -> None:
    message = _FakeMessage()
    locales_path = Path(__file__).resolve().parents[1] / "data" / "locales"
    asyncio.run(
        _reply_response(
            cast(Any, message),
            _response(),
            source_content_type="voice",
            text_to_speech=_FailingTtsProvider(),
            default_locale="en",
            locales_path=locales_path,
        )
    )
    assert message.text_calls == [
        "Done.",
        "I generated the text reply, but voice playback is unavailable right now.",
    ]
    assert message.voice_calls == []
