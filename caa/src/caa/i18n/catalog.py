"""Loads locale catalogs for messages, prompts, signals, and examples.

The catalog is intentionally strict: missing keys raise immediately instead of
degrading quietly. That helps multilingual work, but it also means locale files
must stay structurally aligned or runtime failures will surface quickly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LocaleCatalog:
    locale: str
    messages: dict[str, str]
    prompts: dict[str, str]
    signals: dict[str, list[str]]
    examples: dict[str, str]

    def message(self, key: str) -> str:
        try:
            return self.messages[key]
        except KeyError as exc:
            raise KeyError(f"Missing message key {key!r} for locale {self.locale!r}") from exc

    def prompt(self, key: str) -> str:
        try:
            return self.prompts[key]
        except KeyError as exc:
            raise KeyError(f"Missing prompt key {key!r} for locale {self.locale!r}") from exc

    def signal_list(self, key: str) -> list[str]:
        try:
            return self.signals[key]
        except KeyError as exc:
            raise KeyError(f"Missing signal key {key!r} for locale {self.locale!r}") from exc


@lru_cache(maxsize=8)
def load_catalog(locales_root: Path, locale: str) -> LocaleCatalog:
    path = locales_root / f"{locale}.json"
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return LocaleCatalog(
        locale=str(payload["locale"]),
        messages={str(k): str(v) for k, v in payload["messages"].items()},
        prompts={str(k): str(v) for k, v in payload["prompts"].items()},
        signals={str(k): [str(item) for item in v] for k, v in payload["signals"].items()},
        examples={str(k): str(v) for k, v in payload["examples"].items()},
    )
