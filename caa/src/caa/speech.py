"""Speech I/O provider layer used by Telegram voice-note handling.

The non-obvious split is that STT and TTS are intentionally separate provider
interfaces: AssemblyAI handles voice-in transcription, while ElevenLabs can
handle text-to-speech replies. The policy about when audio is generated does
not live here; this module only exposes synchronous provider adapters that the
Telegram layer can call from worker threads.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Protocol
from urllib.parse import urlencode
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    language_code: str | None = None
    confidence: float | None = None
    metadata: dict[str, str | int | float | bool | None] = field(default_factory=dict)


@dataclass(frozen=True)
class SynthesisResult:
    audio_bytes: bytes
    mime_type: str
    file_name: str
    metadata: dict[str, str | int | float | bool | None] = field(default_factory=dict)


class SpeechToTextProvider(Protocol):
    def is_available(self) -> bool: ...

    def transcribe_voice(
        self,
        audio_bytes: bytes,
        *,
        mime_type: str | None,
        file_name: str,
    ) -> TranscriptionResult: ...


class TextToSpeechProvider(Protocol):
    def is_available(self) -> bool: ...

    def synthesize_text(
        self,
        text: str,
        *,
        locale: str,
    ) -> SynthesisResult: ...


class DisabledSpeechToTextProvider:
    def is_available(self) -> bool:
        return False

    def transcribe_voice(
        self,
        audio_bytes: bytes,
        *,
        mime_type: str | None,
        file_name: str,
    ) -> TranscriptionResult:
        del audio_bytes, mime_type, file_name
        raise RuntimeError("Speech transcription is not configured.")


class DisabledTextToSpeechProvider:
    def is_available(self) -> bool:
        return False

    def synthesize_text(
        self,
        text: str,
        *,
        locale: str,
    ) -> SynthesisResult:
        del text, locale
        raise RuntimeError("Speech synthesis is not configured.")


class AssemblyAiSpeechToTextProvider:
    def __init__(
        self,
        api_key: str,
        *,
        poll_interval_seconds: float = 1.0,
        max_polls: int = 30,
        base_url: str = "https://api.assemblyai.com/v2",
    ) -> None:
        self.api_key = api_key
        self.poll_interval_seconds = poll_interval_seconds
        self.max_polls = max_polls
        self.base_url = base_url.rstrip("/")

    def is_available(self) -> bool:
        return True

    def transcribe_voice(
        self,
        audio_bytes: bytes,
        *,
        mime_type: str | None,
        file_name: str,
    ) -> TranscriptionResult:
        upload_url = self._upload(audio_bytes, mime_type=mime_type)
        transcript_id = self._submit_transcript(upload_url)
        transcript = self._poll_transcript(transcript_id)
        text = str(transcript.get("text") or "").strip()
        if not text:
            raise RuntimeError("AssemblyAI returned an empty transcript.")
        language_code = _to_optional_str(transcript.get("language_code"))
        confidence = _to_optional_float(transcript.get("confidence"))
        metadata: dict[str, str | int | float | bool | None] = {
            "provider": "assemblyai",
            "file_name": file_name,
            "transcript_id": _to_optional_str(transcript.get("id")),
            "status": _to_optional_str(transcript.get("status")),
            "language_code": language_code,
            "confidence": confidence,
        }
        return TranscriptionResult(
            text=text,
            language_code=language_code,
            confidence=confidence,
            metadata=metadata,
        )

    def _upload(self, audio_bytes: bytes, *, mime_type: str | None) -> str:
        headers = self._headers()
        if mime_type:
            headers["Content-Type"] = mime_type
        request = Request(
            f"{self.base_url}/upload",
            data=audio_bytes,
            headers=headers,
            method="POST",
        )
        payload = _read_json(request)
        upload_url = payload.get("upload_url")
        if not upload_url:
            raise RuntimeError("AssemblyAI upload did not return upload_url.")
        return str(upload_url)

    def _submit_transcript(self, upload_url: str) -> str:
        request = Request(
            f"{self.base_url}/transcript",
            data=json.dumps(
                {
                    "audio_url": upload_url,
                    "language_detection": True,
                    "speech_models": ["universal-3-pro", "universal-2"],
                }
            ).encode("utf-8"),
            headers=self._json_headers(),
            method="POST",
        )
        payload = _read_json(request)
        transcript_id = payload.get("id")
        if not transcript_id:
            raise RuntimeError("AssemblyAI transcript submission did not return id.")
        return str(transcript_id)

    def _poll_transcript(self, transcript_id: str) -> dict[str, object]:
        request = Request(
            f"{self.base_url}/transcript/{transcript_id}",
            headers=self._headers(),
            method="GET",
        )
        for _ in range(self.max_polls):
            payload = _read_json(request)
            status = str(payload.get("status") or "")
            if status == "completed":
                return payload
            if status == "error":
                raise RuntimeError(
                    f"AssemblyAI transcription failed: {payload.get('error', 'unknown error')}"
                )
            time.sleep(self.poll_interval_seconds)
        raise RuntimeError("AssemblyAI transcription polling timed out.")

    def _headers(self) -> dict[str, str]:
        return {"authorization": self.api_key}

    def _json_headers(self) -> dict[str, str]:
        headers = self._headers()
        headers["Content-Type"] = "application/json"
        return headers


class ElevenLabsTextToSpeechProvider:
    def __init__(
        self,
        api_key: str,
        *,
        default_voice_id: str,
        voice_ids_by_locale: dict[str, str | None] | None = None,
        model_id: str = "eleven_multilingual_v2",
        output_format: str = "mp3_44100_128",
        base_url: str = "https://api.elevenlabs.io/v1",
    ) -> None:
        self.api_key = api_key
        self.default_voice_id = default_voice_id
        self.voice_ids_by_locale = voice_ids_by_locale or {}
        self.model_id = model_id
        self.output_format = output_format
        self.base_url = base_url.rstrip("/")

    def is_available(self) -> bool:
        return True

    def synthesize_text(
        self,
        text: str,
        *,
        locale: str,
    ) -> SynthesisResult:
        voice_id = self.voice_ids_by_locale.get(locale) or self.default_voice_id
        payload: dict[str, object] = {
            "text": text,
            "model_id": self.model_id,
        }
        language_code = _tts_language_code_for_locale(locale)
        if language_code:
            payload["language_code"] = language_code

        query = urlencode({"output_format": self.output_format})
        request = Request(
            f"{self.base_url}/text-to-speech/{voice_id}?{query}",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "xi-api-key": self.api_key,
                "Content-Type": "application/json",
                "Accept": "audio/mpeg",
            },
            method="POST",
        )
        audio_bytes = _read_bytes(request)
        if not audio_bytes:
            raise RuntimeError("ElevenLabs returned empty audio.")
        return SynthesisResult(
            audio_bytes=audio_bytes,
            mime_type="audio/mpeg",
            file_name=f"caa-reply-{locale}.mp3",
            metadata={
                "provider": "elevenlabs",
                "voice_id": voice_id,
                "model_id": self.model_id,
                "output_format": self.output_format,
                "language_code": language_code,
            },
        )


def build_speech_to_text_provider(api_key: str | None) -> SpeechToTextProvider:
    if not api_key:
        return DisabledSpeechToTextProvider()
    return AssemblyAiSpeechToTextProvider(api_key)


def build_text_to_speech_provider(
    api_key: str | None,
    *,
    default_voice_id: str,
    voice_ids_by_locale: dict[str, str | None] | None = None,
    model_id: str = "eleven_multilingual_v2",
) -> TextToSpeechProvider:
    if not api_key:
        return DisabledTextToSpeechProvider()
    return ElevenLabsTextToSpeechProvider(
        api_key,
        default_voice_id=default_voice_id,
        voice_ids_by_locale=voice_ids_by_locale,
        model_id=model_id,
    )


def locale_from_language_code(language_code: str | None, default_locale: str) -> str:
    if not language_code:
        return default_locale
    normalized = language_code.lower()
    if normalized.startswith("fr"):
        return "fr"
    if normalized.startswith("en"):
        return "en"
    if normalized.startswith("wo"):
        return "wo"
    return default_locale


def _read_json(request: Request) -> dict[str, object]:
    with urlopen(request) as response:
        return json.loads(response.read().decode("utf-8"))


def _read_bytes(request: Request) -> bytes:
    with urlopen(request) as response:
        return response.read()


def _to_optional_str(value: object) -> str | None:
    if value is None:
        return None
    return str(value)


def _to_optional_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return None


def _tts_language_code_for_locale(locale: str) -> str | None:
    normalized = locale.lower()
    if normalized in {"en", "fr"}:
        return normalized
    return None
