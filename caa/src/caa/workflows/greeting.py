"""Legacy `v1` greeting/menu response.

The menu text is hard-coded here because `v1` predates the locale catalog
split. That makes this file easy to read but also makes it a poor long-term home
for multilingual or product-copy changes.
"""

from __future__ import annotations

from caa.schemas import Intent, SupportResponse, WorkflowStatus


def handle_greeting() -> SupportResponse:
    return SupportResponse(
        status=WorkflowStatus.IN_PROGRESS,
        intent=Intent.GREETING,
        message=(
            "Hello. I can help with:\n"
            "- PIN recovery: \"I forgot my PIN\"\n"
            "- Refunds: \"I need a refund for TXN2001\"\n"
            "- Savings vault unlock: \"Unlock vault VAULT3001\"\n"
            "- General questions: \"How long does a refund take?\""
        ),
        next_step="choose_topic",
    )
