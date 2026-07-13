"""CLI entrypoint for REPL and Telegram runtime modes.

This file is intentionally thin: it loads settings, selects the configured
engine line, and wires Telegram plus optional speech providers. The unusual
detail is that voice support is still text-centric: voice notes become
transcripts for the workflow engine, and text-to-speech is only added as an
output convenience when the triggering user turn was also voice-origin.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from uuid import uuid4

from caa.config import load_settings
from caa.engines import (
    EngineOrchestrator,
)
from caa.engines import (
    build_orchestrator as build_versioned_orchestrator,
)
from caa.schemas import UserMessage
from caa.speech import build_speech_to_text_provider, build_text_to_speech_provider
from caa.telegram_bot import build_application


def build_orchestrator(project_root: Path | None = None) -> EngineOrchestrator:
    settings = load_settings(project_root)
    return build_versioned_orchestrator(settings, project_root)


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("caa.engines.v2.llm").setLevel(logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["telegram", "repl"], default="repl")
    parser.add_argument("--repl-chat-id", default=None)
    args = parser.parse_args()
    settings = load_settings()
    orchestrator = build_orchestrator()
    if args.mode == "telegram":
        if not settings.telegram_bot_token:
            raise SystemExit("TELEGRAM_BOT_TOKEN is required for telegram mode.")
        speech_to_text = build_speech_to_text_provider(settings.assemblyai_api_key)
        text_to_speech = build_text_to_speech_provider(
            settings.elevenlabs_api_key,
            default_voice_id=settings.elevenlabs_default_voice_id,
            voice_ids_by_locale={
                "en": settings.elevenlabs_voice_id_en,
                "fr": settings.elevenlabs_voice_id_fr,
                "wo": settings.elevenlabs_voice_id_wo,
            },
            model_id=settings.elevenlabs_model_id,
        )
        application = build_application(
            settings,
            orchestrator,
            speech_to_text,
            text_to_speech,
        )
        application.run_polling()
        return

    repl_chat_id = args.repl_chat_id or f"local-chat-{uuid4().hex[:12]}"
    print(
        "caa repl mode "
        f"[{settings.engine_version}/{settings.default_locale}] [{repl_chat_id}]"
    )
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            break
        if not text:
            continue
        if text in {"quit", "exit"}:
            break
        response = orchestrator.handle_message(
            UserMessage(user_id="local-user", chat_id=repl_chat_id, text=text)
        )
        print(response.message)


if __name__ == "__main__":
    main()
