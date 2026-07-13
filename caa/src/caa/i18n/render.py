"""Renders locale-keyed responses into concrete text payloads.

This is the thin boundary between response keys and user-visible text. It only
handles text payloads today; voice output is intentionally absent here, so a
future TTS path should extend this payload layer rather than bypass it.
"""

from __future__ import annotations

from caa.i18n.catalog import LocaleCatalog
from caa.schemas import ContentItem, SupportResponse


def render_message(catalog: LocaleCatalog, key: str, **params: object) -> str:
    template = catalog.message(key)
    return template.format(**params)


def attach_text_payload(
    response: SupportResponse,
    *,
    locale: str,
    response_key: str,
) -> SupportResponse:
    response.locale = locale
    response.response_key = response_key
    response.items = [
        ContentItem(
            type="text",
            text=response.message,
            languages=[locale],
        )
    ]
    return response
