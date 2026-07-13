"""Legacy `v1` refund workflow helper.

Like the other `v1` workflow helpers, this mixes backend result handling with
English response wording. It still matters for baseline comparison, but new copy
or localization work should not accumulate here.
"""

from __future__ import annotations

from caa.backend.mock_backend import MockBackend
from caa.schemas import Intent, SupportResponse, WorkflowStatus


def handle_refund(backend: MockBackend, transaction_id: str | None) -> SupportResponse:
    if not transaction_id:
        return SupportResponse(
            status=WorkflowStatus.IN_PROGRESS,
            message="Please share the transaction ID for the refund request.",
            intent=Intent.REFUND,
            next_step="collect_transaction_id",
        )
    ok, msg = backend.check_refund_eligibility(transaction_id)
    if not ok:
        return SupportResponse(
            status=WorkflowStatus.REFUSED,
            message=msg,
            intent=Intent.REFUND,
            backend_action="check_refund_eligibility",
        )
    ok, msg = backend.submit_refund(transaction_id)
    return SupportResponse(
        status=WorkflowStatus.COMPLETED if ok else WorkflowStatus.ESCALATED,
        message=(
            f"This prototype uses a mock backend. {msg} "
            "In a real system, this would create a real refund request."
        ),
        intent=Intent.REFUND,
        backend_action="submit_refund",
        data={"transaction_id": transaction_id},
    )
