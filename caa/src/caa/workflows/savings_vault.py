"""Legacy `v1` savings-vault workflow helper.

This helper keeps the old direct-string style and assumes the vault path is
simple enough to fit in one small function. As the unlock flow becomes more
repair-heavy or multilingual, that simplicity becomes a limitation rather than a
benefit.
"""

from __future__ import annotations

from caa.backend.mock_backend import MockBackend
from caa.schemas import Intent, SupportResponse, WorkflowStatus


def handle_savings_vault(
    backend: MockBackend,
    customer_id: str | None,
    vault_id: str | None,
) -> SupportResponse:
    if not customer_id:
        return SupportResponse(
            status=WorkflowStatus.IN_PROGRESS,
            message="Please provide your customer ID to manage the savings vault.",
            intent=Intent.SAVINGS_VAULT,
            next_step="collect_customer_id",
        )
    if not vault_id:
        return SupportResponse(
            status=WorkflowStatus.IN_PROGRESS,
            message="Please provide the savings vault ID you want to unlock.",
            intent=Intent.SAVINGS_VAULT,
            next_step="collect_vault_id",
        )
    ok, msg = backend.unlock_savings_vault(customer_id, vault_id)
    return SupportResponse(
        status=WorkflowStatus.COMPLETED if ok else WorkflowStatus.REFUSED,
        message=(
            f"This prototype uses a mock backend. {msg} "
            "In a real system, this would update the real savings vault state."
        ) if ok else msg,
        intent=Intent.SAVINGS_VAULT,
        backend_action="unlock_savings_vault",
        data={"customer_id": customer_id, "vault_id": vault_id},
    )
