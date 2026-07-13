"""Runtime configuration loader.

Settings are read from environment variables and default to the local fixture
layout under `caa/data/`. One misleading detail is that the Python default
for `engine_version` is still `v1`; the wrapper script currently overrides that
to `v2`, so direct Python invocation and wrapper invocation do not default the
same way.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    engine_version: str
    default_locale: str
    llm_api_key: str | None
    llm_model: str
    llm_base_url: str
    telegram_bot_token: str | None
    assemblyai_api_key: str | None
    elevenlabs_api_key: str | None
    elevenlabs_model_id: str
    elevenlabs_default_voice_id: str
    elevenlabs_voice_id_en: str | None
    elevenlabs_voice_id_fr: str | None
    elevenlabs_voice_id_wo: str | None
    disable_llm: bool
    sqlite_path: Path
    customers_path: Path
    transactions_path: Path
    vaults_path: Path
    faq_path: Path
    locales_path: Path
    log_events: bool


def load_settings(project_root: Path | None = None) -> Settings:
    root = project_root or Path(__file__).resolve().parents[2]
    data_root = root / "data"
    return Settings(
        engine_version=os.getenv("CAA_ENGINE_VERSION", "v1"),
        default_locale=os.getenv("CAA_DEFAULT_LOCALE", "en"),
        llm_api_key=os.getenv("CAA_LLM_API_KEY"),
        llm_model=os.getenv("CAA_LLM_MODEL", "mimo-v2.5"),
        llm_base_url=os.getenv("CAA_LLM_BASE_URL", "https://opencode.ai/zen/go/v1"),
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN"),
        assemblyai_api_key=os.getenv("ASSEMBLYAI_API_KEY"),
        elevenlabs_api_key=os.getenv("ELEVENLABS_API_KEY"),
        elevenlabs_model_id=os.getenv(
            "ELEVENLABS_MODEL_ID",
            "eleven_multilingual_v2",
        ),
        elevenlabs_default_voice_id=os.getenv(
            "ELEVENLABS_DEFAULT_VOICE_ID",
            "JBFqnCBsd6RMkjVDRZzb",
        ),
        elevenlabs_voice_id_en=os.getenv("ELEVENLABS_VOICE_ID_EN"),
        elevenlabs_voice_id_fr=os.getenv("ELEVENLABS_VOICE_ID_FR"),
        elevenlabs_voice_id_wo=os.getenv("ELEVENLABS_VOICE_ID_WO"),
        disable_llm=os.getenv("CAA_DISABLE_LLM", "0") == "1",
        sqlite_path=Path(
            os.getenv("CAA_SQLITE_PATH", str(root / "caa.sqlite3"))
        ),
        customers_path=Path(
            os.getenv("CAA_CUSTOMERS_PATH", str(data_root / "mock_customers.json"))
        ),
        transactions_path=Path(
            os.getenv("CAA_TRANSACTIONS_PATH", str(data_root / "mock_transactions.json"))
        ),
        vaults_path=Path(
            os.getenv("CAA_VAULTS_PATH", str(data_root / "mock_vaults.json"))
        ),
        faq_path=Path(os.getenv("CAA_FAQ_PATH", str(data_root / "faq.json"))),
        locales_path=Path(
            os.getenv("CAA_LOCALES_PATH", str(data_root / "locales"))
        ),
        log_events=os.getenv("CAA_LOG_EVENTS", "1") != "0",
    )
