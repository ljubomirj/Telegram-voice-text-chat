from __future__ import annotations

import json
from typing import Any, cast
from urllib.request import Request

from caa.speech import (
    AssemblyAiSpeechToTextProvider,
    DisabledSpeechToTextProvider,
    DisabledTextToSpeechProvider,
    ElevenLabsTextToSpeechProvider,
    locale_from_language_code,
)


class _FakeHttpResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        del exc_type, exc, tb
        return None


class _FakeBinaryResponse:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def read(self) -> bytes:
        return self.payload

    def __enter__(self) -> _FakeBinaryResponse:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        del exc_type, exc, tb
        return None


def test_locale_from_language_code_maps_supported_locales() -> None:
    assert locale_from_language_code("fr", "en") == "fr"
    assert locale_from_language_code("en_us", "fr") == "en"
    assert locale_from_language_code("wo", "en") == "wo"
    assert locale_from_language_code("es", "en") == "en"
    assert locale_from_language_code(None, "fr") == "fr"


def test_disabled_speech_provider_is_unavailable() -> None:
    provider = DisabledSpeechToTextProvider()
    assert provider.is_available() is False


def test_disabled_tts_provider_is_unavailable() -> None:
    provider = DisabledTextToSpeechProvider()
    assert provider.is_available() is False


def test_assemblyai_provider_transcribes_with_polling(monkeypatch: Any) -> None:
    requests_seen: list[tuple[str, str]] = []

    def fake_urlopen(request: Request) -> _FakeHttpResponse:
        requests_seen.append((request.full_url, request.get_method()))
        if request.full_url.endswith("/upload"):
            return _FakeHttpResponse({"upload_url": "https://upload.example/audio.ogg"})
        if request.full_url.endswith("/transcript") and request.get_method() == "POST":
            return _FakeHttpResponse({"id": "tr_123"})
        if request.full_url.endswith("/transcript/tr_123"):
            return _FakeHttpResponse(
                {
                    "id": "tr_123",
                    "status": "completed",
                    "text": "Je veux un remboursement",
                    "language_code": "fr",
                    "confidence": 0.91,
                }
            )
        raise AssertionError(f"Unexpected request: {request.full_url}")

    monkeypatch.setattr("caa.speech.urlopen", fake_urlopen)
    provider = AssemblyAiSpeechToTextProvider(
        "test-key",
        poll_interval_seconds=0,
        max_polls=2,
    )
    result = provider.transcribe_voice(
        b"voice-bytes",
        mime_type="audio/ogg",
        file_name="telegram_voice_abc.ogg",
    )
    assert result.text == "Je veux un remboursement"
    assert result.language_code == "fr"
    assert result.confidence == 0.91
    assert result.metadata["provider"] == "assemblyai"
    assert requests_seen == [
        ("https://api.assemblyai.com/v2/upload", "POST"),
        ("https://api.assemblyai.com/v2/transcript", "POST"),
        ("https://api.assemblyai.com/v2/transcript/tr_123", "GET"),
    ]


def test_elevenlabs_provider_synthesizes_audio(monkeypatch: Any) -> None:
    requests_seen: list[tuple[str, str, bytes | None]] = []

    def fake_urlopen(request: Request) -> _FakeBinaryResponse:
        requests_seen.append(
            (
                request.full_url,
                request.get_method(),
                cast(bytes | None, request.data),
            )
        )
        return _FakeBinaryResponse(b"fake-mp3-bytes")

    monkeypatch.setattr("caa.speech.urlopen", fake_urlopen)
    provider = ElevenLabsTextToSpeechProvider(
        "test-key",
        default_voice_id="voice-default",
        voice_ids_by_locale={"fr": "voice-fr"},
        model_id="eleven_multilingual_v2",
    )
    result = provider.synthesize_text("Bonjour", locale="fr")
    assert result.audio_bytes == b"fake-mp3-bytes"
    assert result.mime_type == "audio/mpeg"
    assert result.metadata["provider"] == "elevenlabs"
    assert result.metadata["voice_id"] == "voice-fr"
    assert requests_seen == [
        (
            "https://api.elevenlabs.io/v1/text-to-speech/voice-fr?output_format=mp3_44100_128",
            "POST",
            b'{"text": "Bonjour", "model_id": "eleven_multilingual_v2", "language_code": "fr"}',
        )
    ]
