"""Builder for the locale-aware `v2` stack.

`v2` keeps deterministic policy in Python but moves prompts and user-visible
strings into locale catalogs. A current limitation is that the catalog is chosen
once at build time, so per-chat locale switching is still incomplete even though
voice metadata and replay fixtures now carry language information.
"""

from __future__ import annotations

from pathlib import Path

from caa.backend.mock_backend import MockBackend
from caa.config import Settings
from caa.engines.v2.llm import LLMClientV2
from caa.engines.v2.orchestrator import OrchestratorV2
from caa.i18n.catalog import load_catalog
from caa.storage.db import SessionStore
from caa.storage.events import EventLogger


def build_v2_orchestrator(settings: Settings, project_root: Path | None = None) -> OrchestratorV2:
    del project_root
    catalog = load_catalog(settings.locales_path, settings.default_locale)
    backend = MockBackend(
        settings.customers_path,
        settings.transactions_path,
        settings.vaults_path,
        settings.faq_path,
    )
    llm = LLMClientV2(settings, catalog)
    session_store = SessionStore(settings.sqlite_path)
    event_logger = (
        EventLogger(settings.sqlite_path.with_suffix('.events.jsonl'))
        if settings.log_events
        else None
    )
    return OrchestratorV2(backend, llm, session_store, event_logger, catalog)
