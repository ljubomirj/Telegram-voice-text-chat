"""Builder for the legacy `v1` orchestrator stack.

`v1` is kept for comparison and regression, not because it is the preferred
runtime. The stack is intentionally thin, but it preserves older design smells:
English-first responses, heuristic fallbacks, and orchestrator-level phrase
handling that `v2` is gradually moving out into locale catalogs and schemas.
"""

from __future__ import annotations

from pathlib import Path

from caa.backend.mock_backend import MockBackend
from caa.config import Settings
from caa.llm import LLMClient
from caa.orchestrator import Orchestrator
from caa.storage.db import SessionStore
from caa.storage.events import EventLogger


def build_v1_orchestrator(settings: Settings, project_root: Path | None = None) -> Orchestrator:
    del project_root
    backend = MockBackend(
        settings.customers_path,
        settings.transactions_path,
        settings.vaults_path,
        settings.faq_path,
    )
    llm = LLMClient(settings)
    session_store = SessionStore(settings.sqlite_path)
    event_logger = (
        EventLogger(settings.sqlite_path.with_suffix(".events.jsonl"))
        if settings.log_events
        else None
    )
    return Orchestrator(backend, llm, session_store, event_logger)
