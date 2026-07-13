"""Legacy `v1` PIN recovery workflow helper.

This helper is a thin wrapper around the mock backend and returns English
user-facing text directly. That is convenient for the baseline engine, but it
also shows why `v1` is not a good place to keep growing multilingual behavior.
"""

from __future__ import annotations

from caa.backend.mock_backend import MockBackend
from caa.schemas import Intent, SupportResponse, WorkflowStatus


def handle_pin_recovery(backend: MockBackend, customer_id: str | None) -> SupportResponse:
    if not customer_id:
        return SupportResponse(
            status=WorkflowStatus.IN_PROGRESS,
            message="Please provide your customer ID so I can start PIN recovery.",
            intent=Intent.PIN_RECOVERY,
            next_step="collect_customer_id",
        )
    ok, msg = backend.verify_pin_recovery(customer_id)
    if not ok:
        return SupportResponse(
            status=WorkflowStatus.REFUSED,
            message=msg,
            intent=Intent.PIN_RECOVERY,
            backend_action="verify_pin_recovery",
        )
    ok, msg = backend.start_pin_reset(customer_id)
    return SupportResponse(
        status=WorkflowStatus.COMPLETED if ok else WorkflowStatus.ESCALATED,
        message=(
            f"This prototype uses a mock backend. {msg} "
            "In a real system, the next step would be a real PIN reset flow."
        ),
        intent=Intent.PIN_RECOVERY,
        backend_action="start_pin_reset",
        data={"customer_id": customer_id},
    )
