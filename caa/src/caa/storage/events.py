"""Append-only JSONL event logger.

This is the durable audit and replay source of truth, not the SQLite session
store. It writes each turn as a flat record, which is easy to inspect and
export, but it also means schema drift here needs to be managed carefully
because old logs remain in circulation.
"""

from __future__ import annotations

import json
from pathlib import Path

from caa.schemas import EventRecord


class EventLogger:
    def __init__(self, path: Path) -> None:
        self.path = path

    def append(self, event: EventRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event.model_dump(), ensure_ascii=True) + "\n")
