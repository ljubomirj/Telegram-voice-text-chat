"""State-specific decision shapes for the `v2` extraction boundary.

These schemas are the practical substitute for a full grammar-constrained
dialogue engine on a hosted LLM API: each workflow state only allows a narrow
set of decision kinds and slot fields. The tradeoff is maintenance overhead:
every new state or repair path needs a schema update here and matching logic in
the orchestrator and locale catalogs.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from caa.schemas import Intent, LLMDecision, SessionState, WorkflowStatus

StateSchemaName = Literal[
    "start",
    "collect_customer_id",
    "collect_transaction_id",
    "collect_vault_id",
    "completed_follow_up",
]


class _BaseStateDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision_kind: str
    intent: Intent
    confidence: float = Field(ge=0.0, le=1.0)
    wrong_slot_type: str | None = None
    customer_id: str | None = None
    transaction_id: str | None = None
    vault_id: str | None = None
    free_text_question: str | None = None
    rationale: str | None = None

    @model_validator(mode="after")
    def validate_decision_semantics(self) -> _BaseStateDecision:
        if self.decision_kind == "start_task" and self.intent not in {
            Intent.PIN_RECOVERY,
            Intent.REFUND,
            Intent.SAVINGS_VAULT,
        }:
            raise ValueError("start_task requires a supported actionable intent")
        if self.decision_kind == "greeting" and self.intent != Intent.GREETING:
            raise ValueError("greeting requires the greeting intent")
        if self.decision_kind == "general_info" and self.intent != Intent.GENERAL_INFO:
            raise ValueError("general_info requires the general_info intent")
        return self


class StartStateDecision(_BaseStateDecision):
    decision_kind: Literal[
        "greeting",
        "start_task",
        "menu_request",
        "help_follow_up",
        "general_info",
        "unknown",
    ]


class CollectCustomerIdDecision(_BaseStateDecision):
    decision_kind: Literal[
        "provide_expected_slot",
        "wrong_slot_type",
        "invalid_expected_slot",
        "menu_request",
        "help_follow_up",
        "general_info",
        "unknown",
    ]
    wrong_slot_type: Literal["transaction_id", "vault_id"] | None = None


class CollectTransactionIdDecision(_BaseStateDecision):
    decision_kind: Literal[
        "provide_expected_slot",
        "wrong_slot_type",
        "invalid_expected_slot",
        "menu_request",
        "help_follow_up",
        "general_info",
        "unknown",
    ]
    wrong_slot_type: Literal["customer_id", "vault_id"] | None = None


class CollectVaultIdDecision(_BaseStateDecision):
    decision_kind: Literal[
        "provide_expected_slot",
        "wrong_slot_type",
        "invalid_expected_slot",
        "menu_request",
        "help_follow_up",
        "general_info",
        "unknown",
    ]
    wrong_slot_type: Literal["customer_id", "transaction_id"] | None = None


class CompletedFollowUpDecision(_BaseStateDecision):
    decision_kind: Literal[
        "menu_request",
        "help_follow_up",
        "start_task",
        "general_info",
        "unknown",
    ]


DECISION_MODELS: dict[StateSchemaName, type[_BaseStateDecision]] = {
    "start": StartStateDecision,
    "collect_customer_id": CollectCustomerIdDecision,
    "collect_transaction_id": CollectTransactionIdDecision,
    "collect_vault_id": CollectVaultIdDecision,
    "completed_follow_up": CompletedFollowUpDecision,
}

PROMPT_KEYS: dict[StateSchemaName, str] = {
    "start": "extract.start_system",
    "collect_customer_id": "extract.collect_customer_id_system",
    "collect_transaction_id": "extract.collect_transaction_id_system",
    "collect_vault_id": "extract.collect_vault_id_system",
    "completed_follow_up": "extract.completed_follow_up_system",
}


def schema_name_for_state(state: SessionState) -> StateSchemaName:
    if state.last_outcome_status == WorkflowStatus.COMPLETED:
        return "completed_follow_up"
    if state.active_intent == Intent.PIN_RECOVERY and not state.slots.get("customer_id"):
        return "collect_customer_id"
    if (
        state.active_intent == Intent.SAVINGS_VAULT
        and not state.slots.get("customer_id")
    ):
        return "collect_customer_id"
    if state.active_intent == Intent.REFUND and not state.slots.get("transaction_id"):
        return "collect_transaction_id"
    if (
        state.active_intent == Intent.SAVINGS_VAULT
        and state.slots.get("customer_id")
        and not state.slots.get("vault_id")
    ):
        return "collect_vault_id"
    return "start"


def prompt_key_for_schema(schema_name: StateSchemaName) -> str:
    return PROMPT_KEYS[schema_name]


def model_for_schema(schema_name: StateSchemaName) -> type[_BaseStateDecision]:
    return DECISION_MODELS[schema_name]


def to_llm_decision(
    decision: _BaseStateDecision,
    schema_name: StateSchemaName,
) -> LLMDecision:
    return LLMDecision(
        intent=decision.intent,
        confidence=decision.confidence,
        state_schema=schema_name,
        decision_kind=decision.decision_kind,
        wrong_slot_type=decision.wrong_slot_type,
        customer_id=decision.customer_id,
        transaction_id=decision.transaction_id,
        vault_id=decision.vault_id,
        free_text_question=decision.free_text_question,
        rationale=decision.rationale,
    )
