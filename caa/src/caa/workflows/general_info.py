"""Legacy `v1` general-info workflow helper.

This file is intentionally tiny and English-only because `v1` keeps wording in
workflow helpers. In `v2`, the equivalent behavior is mostly routed through
response keys and locale catalogs instead of these hard-coded strings.
"""

from __future__ import annotations

from caa.backend.mock_backend import MockBackend
from caa.schemas import Intent, SupportResponse, WorkflowStatus


def handle_general_info(backend: MockBackend, question: str | None) -> SupportResponse:
    if not question:
        return SupportResponse(
            status=WorkflowStatus.IN_PROGRESS,
            message="Please ask your question and I will try to help.",
            intent=Intent.GENERAL_INFO,
            next_step="collect_question",
        )
    return SupportResponse(
        status=WorkflowStatus.COMPLETED,
        message=backend.search_faq(question),
        intent=Intent.GENERAL_INFO,
        backend_action="search_faq",
    )
