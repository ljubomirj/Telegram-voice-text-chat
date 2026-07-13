"""Telegram adapter for text input, voice-note STT, and conditional voice reply.

The key policy detail is that TTS is not a general reply mode. The adapter only
generates a spoken reply when the triggering user turn came from a voice note,
so typed chats stay text-only. That keeps the output predictable while still
making voice interactions feel conversational.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from io import BytesIO
from pathlib import Path
from typing import Protocol

from telegram import InputFile, Message, Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from caa.config import Settings
from caa.i18n.catalog import load_catalog
from caa.i18n.render import render_message
from caa.schemas import SupportResponse, UserMessage
from caa.speech import (
    SpeechToTextProvider,
    TextToSpeechProvider,
    locale_from_language_code,
)


class MessageHandlerEngine(Protocol):
    def handle_message(self, message: UserMessage) -> SupportResponse: ...


def build_application(
    settings: Settings,
    orchestrator: MessageHandlerEngine,
    speech_to_text: SpeechToTextProvider,
    text_to_speech: TextToSpeechProvider,
) -> Application:
    assert settings.telegram_bot_token is not None
    application = Application.builder().token(settings.telegram_bot_token).build()

    async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        if update.message is None:
            return
        await update.message.reply_text(
            "Hello. I can help with PIN recovery, refunds, savings vault "
            "unlocks, and general questions."
        )

    async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        if update.message is None or update.effective_user is None or update.effective_chat is None:
            return
        text = update.message.text or ""
        print(f">>> TG text [{update.effective_user.id}]: {text!r}")
        response = orchestrator.handle_message(
            UserMessage(
                user_id=str(update.effective_user.id),
                chat_id=str(update.effective_chat.id),
                text=text,
            )
        )
        print(
            f"<<< response: status={response.status.value} "
            f"intent={response.intent.value} key={response.response_key}"
        )
        print(f"<<< message: {response.message[:100]}")
        await _reply_response(
            update.message,
            response,
            source_content_type="text",
            text_to_speech=text_to_speech,
            default_locale=settings.default_locale,
            locales_path=settings.locales_path,
        )

    async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        if (
            update.message is None
            or update.message.voice is None
            or update.effective_user is None
            or update.effective_chat is None
        ):
            return
        locale = settings.default_locale
        catalog = load_catalog(settings.locales_path, locale)
        if not speech_to_text.is_available():
            await update.message.reply_text(
                render_message(catalog, "voice.transcription_unavailable")
            )
            return

        telegram_file = await update.message.voice.get_file()
        audio_buffer = await telegram_file.download_as_bytearray()
        try:
            transcript = await asyncio.to_thread(
                speech_to_text.transcribe_voice,
                bytes(audio_buffer),
                mime_type="audio/ogg",
                file_name=f"telegram_voice_{update.message.voice.file_unique_id}.ogg",
            )
        except Exception:
            await update.message.reply_text(
                render_message(catalog, "voice.transcription_failed")
            )
            return

        detected_locale = locale_from_language_code(
            transcript.language_code, settings.default_locale
        )
        transcript_catalog = load_catalog(settings.locales_path, detected_locale)
        transcript_text = transcript.text
        await update.message.reply_text(
            render_message(
                transcript_catalog,
                "voice.transcript_echo",
                language_code=transcript.language_code or detected_locale,
                transcript_text=transcript_text,
            )
        )

        print(
            f">>> TG voice transcript [{update.effective_user.id}]: "
            f"{transcript_text!r} (locale={detected_locale})"
        )
        response = orchestrator.handle_message(
            UserMessage(
                user_id=str(update.effective_user.id),
                chat_id=str(update.effective_chat.id),
                text=transcript_text,
                content_type="voice",
                languages=[detected_locale],
                metadata={
                    "source_message_id": update.message.message_id,
                    "telegram_file_id": update.message.voice.file_id,
                    "telegram_file_unique_id": update.message.voice.file_unique_id,
                    "duration_seconds": _duration_seconds(update.message.voice.duration),
                    "stt_language_code": transcript.language_code,
                    "stt_confidence": transcript.confidence,
                    "stt_provider": transcript.metadata.get("provider"),
                },
            )
        )
        print(
            f"<<< response: status={response.status.value} "
            f"intent={response.intent.value} key={response.response_key}"
        )
        print(f"<<< message: {response.message[:100]}")
        await _reply_response(
            update.message,
            response,
            source_content_type="voice",
            text_to_speech=text_to_speech,
            default_locale=detected_locale,
            locales_path=settings.locales_path,
        )

    application.add_handler(CommandHandler("start", start))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    application.add_handler(MessageHandler(filters.VOICE, handle_voice))
    return application


async def _reply_response(
    message: Message,
    response: SupportResponse,
    *,
    source_content_type: str,
    text_to_speech: TextToSpeechProvider,
    default_locale: str,
    locales_path: Path,
) -> None:
    spoken_parts: list[str] = []
    for item in response.items:
        if item.type == "text":
            await message.reply_text(item.text)
            spoken_parts.append(item.text)
    if source_content_type != "voice" or not spoken_parts or not text_to_speech.is_available():
        return
    locale = _response_locale(response, default_locale)
    try:
        synthesis = await asyncio.to_thread(
            text_to_speech.synthesize_text,
            "\n\n".join(spoken_parts),
            locale=locale,
        )
    except Exception:
        catalog = load_catalog(locales_path, locale)
        await message.reply_text(render_message(catalog, "voice.tts_failed"))
        return
    await message.reply_voice(
        voice=InputFile(
            BytesIO(synthesis.audio_bytes),
            filename=synthesis.file_name,
        )
    )


def _duration_seconds(value: int | timedelta) -> int:
    if isinstance(value, timedelta):
        return int(value.total_seconds())
    return int(value)


def _response_locale(response: SupportResponse, default_locale: str) -> str:
    if response.locale:
        return response.locale
    for item in response.items:
        if item.languages:
            return item.languages[0]
    return default_locale
