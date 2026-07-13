"""Deterministic policy engine for the locale-aware `v2` runtime.

This file is the real control plane: it consumes structured extraction output,
owns workflow state, and decides when actions complete, refuse, or escalate. A
likely improvement area is that some repair and routing logic still lives here
as Python branching rather than purely as response keys plus declarative state
rules, so the policy/language separation is better than `v1` but not complete.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime

from caa.backend.mock_backend import MockBackend
from caa.engines.v2.llm import LLMClientV2
from caa.i18n.catalog import LocaleCatalog
from caa.i18n.render import attach_text_payload, render_message
from caa.policies.guardrails import should_escalate, should_refuse
from caa.schemas import (
    ConversationTurn,
    EventRecord,
    Intent,
    LLMDecision,
    SessionState,
    SupportResponse,
    TurnFrameFill,
    UserMessage,
    WorkflowStatus,
)
from caa.storage.db import SessionStore
from caa.storage.events import EventLogger


class OrchestratorV2:
    def __init__(
        self,
        backend: MockBackend,
        llm: LLMClientV2,
        session_store: SessionStore,
        event_logger: EventLogger | None,
        catalog: LocaleCatalog,
    ) -> None:
        self.backend = backend
        self.llm = llm
        self.session_store = session_store
        self.event_logger = event_logger
        self.catalog = catalog

    def handle_message(self, message: UserMessage) -> SupportResponse:
        state = self.session_store.load(message.chat_id) or SessionState(
            user_id=message.user_id,
            chat_id=message.chat_id,
        )
        state.turn_count += 1

        if should_refuse(message.text):
            response = self._response(
                status=WorkflowStatus.REFUSED,
                intent=Intent.UNKNOWN,
                response_key="error.request_refused",
            )
            self._save(state, message, response, {})
            return response

        menu_response = self._handle_menu_request(state, message.text)
        if menu_response is not None:
            self._save(state, message, menu_response, {})
            return menu_response

        confirmation_response = self._handle_confirmation_turn(state, message.text)
        if confirmation_response is not None:
            self._save(state, message, confirmation_response, {})
            return confirmation_response

        decision = self.llm.extract_decision(message.text, state)
        completed_state_response = self._handle_completed_state_transition(state, decision)
        if completed_state_response is not None:
            self._save(state, message, completed_state_response, decision.model_dump())
            return completed_state_response
        decision_menu_response = self._handle_menu_request_from_decision(state, decision)
        if decision_menu_response is not None:
            self._save(state, message, decision_menu_response, decision.model_dump())
            return decision_menu_response
        suspicious_id_response = self._handle_suspicious_identifier(
            state, message.text, decision
        )
        if suspicious_id_response is not None:
            self._save(state, message, suspicious_id_response, decision.model_dump())
            return suspicious_id_response

        self._merge_slots_from_decision(state, decision)
        self._record_frame_fill(state, decision)

        slot_validation_response = self._handle_expected_slot_validation(
            state, message.text, decision
        )
        if slot_validation_response is not None:
            self._save(state, message, slot_validation_response, decision.model_dump())
            return slot_validation_response

        contextual = self._handle_contextual_follow_up(state, decision)
        if contextual is not None:
            self._save(state, message, contextual, decision.model_dump())
            return contextual

        effective_intent = (
            decision.intent if decision.intent != Intent.UNKNOWN else state.active_intent
        )
        if effective_intent == Intent.UNKNOWN and should_escalate(
            decision.intent, decision.confidence
        ):
            response = self._response(
                status=WorkflowStatus.ESCALATED,
                intent=Intent.UNKNOWN,
                response_key="error.unknown_request_escalated",
            )
            self._save(state, message, response, decision.model_dump())
            return response

        state.active_intent = effective_intent
        response = self._dispatch(state, effective_intent, decision, message.text)
        self._save(state, message, response, decision.model_dump())
        return response

    def _dispatch(
        self,
        state: SessionState,
        effective_intent: Intent,
        decision: LLMDecision,
        raw_text: str,
    ) -> SupportResponse:
        if effective_intent == Intent.GREETING:
            state.workflow_step = "greeting"
            return self._response(
                status=WorkflowStatus.IN_PROGRESS,
                intent=Intent.GREETING,
                response_key="menu.top_level",
                next_step="choose_topic",
            )
        if effective_intent == Intent.PIN_RECOVERY:
            state.workflow_step = "pin_recovery"
            if not state.slots.get("customer_id"):
                return self._response(
                    status=WorkflowStatus.IN_PROGRESS,
                    intent=Intent.PIN_RECOVERY,
                    response_key="prompt.collect_customer_id.pin_recovery",
                    next_step="collect_customer_id",
                )
            if self._requires_confirmation(state, Intent.PIN_RECOVERY):
                return self._ask_for_confirmation(state, Intent.PIN_RECOVERY)
            customer_id = state.slots["customer_id"]
            customer = self.backend.get_customer(customer_id)
            if customer is None:
                state.slots.pop("customer_id", None)
                return self._response(
                    status=WorkflowStatus.REFUSED,
                    intent=Intent.PIN_RECOVERY,
                    response_key="error.customer_not_found",
                    backend_action="verify_pin_recovery",
                    customer_id=customer_id,
                )
            if customer.get("pin_locked"):
                return self._response(
                    status=WorkflowStatus.REFUSED,
                    intent=Intent.PIN_RECOVERY,
                    response_key="error.customer_verification_blocked",
                    backend_action="verify_pin_recovery",
                )
            return self._response(
                status=WorkflowStatus.COMPLETED,
                intent=Intent.PIN_RECOVERY,
                response_key="success.pin_reset_started",
                backend_action="start_pin_reset",
                customer_id=customer_id,
                data={"customer_id": customer_id},
            )
        if effective_intent == Intent.REFUND:
            state.workflow_step = "refund"
            if not state.slots.get("transaction_id"):
                return self._response(
                    status=WorkflowStatus.IN_PROGRESS,
                    intent=Intent.REFUND,
                    response_key="prompt.collect_transaction_id.refund",
                    next_step="collect_transaction_id",
                )
            if self._requires_confirmation(state, Intent.REFUND):
                return self._ask_for_confirmation(state, Intent.REFUND)
            transaction_id = state.slots["transaction_id"]
            txn = self.backend.get_transaction(transaction_id)
            if txn is None:
                state.slots.pop("transaction_id", None)
                return self._response(
                    status=WorkflowStatus.REFUSED,
                    intent=Intent.REFUND,
                    response_key="error.transaction_not_found",
                    backend_action="check_refund_eligibility",
                    transaction_id=transaction_id,
                )
            if txn.get("refundable") is not True:
                return self._response(
                    status=WorkflowStatus.REFUSED,
                    intent=Intent.REFUND,
                    response_key="error.transaction_not_eligible",
                    backend_action="check_refund_eligibility",
                )
            return self._response(
                status=WorkflowStatus.COMPLETED,
                intent=Intent.REFUND,
                response_key="success.refund_submitted",
                backend_action="submit_refund",
                transaction_id=transaction_id,
                data={"transaction_id": transaction_id},
            )
        if effective_intent == Intent.SAVINGS_VAULT:
            state.workflow_step = "savings_vault"
            if not state.slots.get("customer_id"):
                return self._response(
                    status=WorkflowStatus.IN_PROGRESS,
                    intent=Intent.SAVINGS_VAULT,
                    response_key="prompt.collect_customer_id.savings_vault",
                    next_step="collect_customer_id",
                )
            if not state.slots.get("vault_id"):
                return self._response(
                    status=WorkflowStatus.IN_PROGRESS,
                    intent=Intent.SAVINGS_VAULT,
                    response_key="prompt.collect_vault_id.savings_vault",
                    next_step="collect_vault_id",
                )
            if self._requires_confirmation(state, Intent.SAVINGS_VAULT):
                return self._ask_for_confirmation(state, Intent.SAVINGS_VAULT)
            customer_id = state.slots["customer_id"]
            vault_id = state.slots["vault_id"]
            vault = self.backend.get_savings_vault(customer_id, vault_id)
            if vault is None:
                state.slots.pop("vault_id", None)
                return self._response(
                    status=WorkflowStatus.REFUSED,
                    intent=Intent.SAVINGS_VAULT,
                    response_key="error.vault_not_found",
                    backend_action="unlock_savings_vault",
                    customer_id=customer_id,
                    vault_id=vault_id,
                )
            if not vault.get("locked", False):
                return self._response(
                    status=WorkflowStatus.REFUSED,
                    intent=Intent.SAVINGS_VAULT,
                    response_key="error.vault_already_unlocked",
                    backend_action="unlock_savings_vault",
                    vault_id=vault_id,
                )
            if not vault.get("unlock_allowed", False):
                return self._response(
                    status=WorkflowStatus.REFUSED,
                    intent=Intent.SAVINGS_VAULT,
                    response_key="error.vault_unlock_blocked",
                    backend_action="unlock_savings_vault",
                    vault_id=vault_id,
                )
            return self._response(
                status=WorkflowStatus.COMPLETED,
                intent=Intent.SAVINGS_VAULT,
                response_key="success.vault_unlocked",
                backend_action="unlock_savings_vault",
                customer_id=customer_id,
                vault_id=vault_id,
                data={"customer_id": customer_id, "vault_id": vault_id},
            )
        state.workflow_step = "general_info"
        return self._handle_general_info(decision.free_text_question or raw_text)

    def _handle_general_info(self, raw_text: str) -> SupportResponse:
        lower = raw_text.lower()
        if any(phrase.lower() in lower for phrase in self.catalog.signal_list("refund")):
            return self._response(
                status=WorkflowStatus.COMPLETED,
                intent=Intent.GENERAL_INFO,
                response_key="faq.refund_timing",
                backend_action="search_faq",
            )
        return self._response(
            status=WorkflowStatus.IN_PROGRESS,
            intent=Intent.GENERAL_INFO,
            response_key="prompt.collect_question.general_info",
            next_step="collect_question",
        )

    def _handle_menu_request(
        self,
        state: SessionState,
        raw_text: str,
    ) -> SupportResponse | None:
        lower = raw_text.lower().strip()
        if not _contains_any(lower, self.catalog.signal_list("menu_requests")):
            return None
        self._reset_active_context(state)
        return self._response(
            status=WorkflowStatus.IN_PROGRESS,
            intent=Intent.GREETING,
            response_key="menu.top_level",
            next_step="choose_topic",
        )

    def _handle_menu_request_from_decision(
        self,
        state: SessionState,
        decision: LLMDecision,
    ) -> SupportResponse | None:
        if decision.decision_kind != "menu_request":
            return None
        self._reset_active_context(state)
        return self._response(
            status=WorkflowStatus.IN_PROGRESS,
            intent=Intent.GREETING,
            response_key="menu.top_level",
            next_step="choose_topic",
        )

    def _handle_completed_state_transition(
        self,
        state: SessionState,
        decision: LLMDecision,
    ) -> SupportResponse | None:
        if state.last_outcome_status != WorkflowStatus.COMPLETED:
            return None
        if decision.decision_kind == "help_follow_up":
            return None
        if decision.decision_kind == "menu_request":
            self._reset_active_context(state)
            return self._response(
                status=WorkflowStatus.IN_PROGRESS,
                intent=Intent.GREETING,
                response_key="menu.top_level",
                next_step="choose_topic",
            )
        if decision.decision_kind in {"start_task", "general_info"}:
            self._reset_active_context(state)
        return None

    def _handle_contextual_follow_up(
        self,
        state: SessionState,
        decision: LLMDecision,
    ) -> SupportResponse | None:
        if decision.decision_kind != "help_follow_up":
            return None
        if (
            state.active_intent == Intent.PIN_RECOVERY
            and state.last_outcome_status == WorkflowStatus.COMPLETED
        ):
            return self._response(
                status=WorkflowStatus.COMPLETED,
                intent=Intent.PIN_RECOVERY,
                response_key="follow_up.pin_completed",
            )
        if state.active_intent != Intent.UNKNOWN:
            return self._response(
                status=WorkflowStatus.IN_PROGRESS,
                intent=state.active_intent,
                response_key="follow_up.generic_context",
            )
        return None

    def _handle_suspicious_identifier(
        self,
        state: SessionState,
        raw_text: str,
        decision: LLMDecision,
    ) -> SupportResponse | None:
        checks = [
            ("label.customer_id", decision.customer_id, Intent.PIN_RECOVERY),
            ("label.transaction_id", decision.transaction_id, Intent.REFUND),
            ("label.vault_id", decision.vault_id, Intent.SAVINGS_VAULT),
        ]
        for label_key, extracted_id, fallback_intent in checks:
            if extracted_id and _identifier_needs_confirmation(raw_text, extracted_id):
                label = self.catalog.message(label_key)
                intent = decision.intent
                if intent == Intent.UNKNOWN:
                    intent = (
                        state.active_intent
                        if state.active_intent != Intent.UNKNOWN
                        else fallback_intent
                    )
                return self._response(
                    status=WorkflowStatus.IN_PROGRESS,
                    intent=intent,
                    response_key="confirm.suspicious_identifier",
                    label=label,
                    value=extracted_id,
                    next_step=f"confirm_{label_key.split('.')[-1]}",
                )
        return None

    def _handle_expected_slot_validation(
        self,
        state: SessionState,
        raw_text: str,
        decision: LLMDecision,
    ) -> SupportResponse | None:
        waiting_for_pin_customer = (
            state.workflow_step == "pin_recovery" and not state.slots.get("customer_id")
        )
        waiting_for_refund_transaction = (
            state.workflow_step == "refund" and not state.slots.get("transaction_id")
        )
        waiting_for_vault_customer = (
            state.workflow_step == "savings_vault" and not state.slots.get("customer_id")
        )
        waiting_for_vault_id = (
            state.workflow_step == "savings_vault"
            and state.slots.get("customer_id")
            and not state.slots.get("vault_id")
        )
        if not (
            waiting_for_pin_customer
            or waiting_for_refund_transaction
            or waiting_for_vault_customer
            or waiting_for_vault_id
        ):
            return None
        if state.workflow_step == "pin_recovery" and not state.slots.get("customer_id"):
            return self._validate_expected_customer_id(raw_text, decision)
        if state.workflow_step == "refund" and not state.slots.get("transaction_id"):
            return self._validate_expected_transaction_id(raw_text, decision)
        if state.workflow_step == "savings_vault" and not state.slots.get("customer_id"):
            return self._validate_expected_customer_id(raw_text, decision)
        if (
            state.workflow_step == "savings_vault"
            and state.slots.get("customer_id")
            and not state.slots.get("vault_id")
        ):
            return self._validate_expected_vault_id(raw_text, decision)
        return None

    def _validate_expected_customer_id(
        self,
        raw_text: str,
        decision: LLMDecision,
    ) -> SupportResponse | None:
        if decision.decision_kind == "provide_expected_slot" and decision.customer_id:
            return None
        if decision.decision_kind == "wrong_slot_type":
            return self._response(
                status=WorkflowStatus.IN_PROGRESS,
                intent=(
                    Intent.PIN_RECOVERY
                    if decision.intent == Intent.UNKNOWN
                    else decision.intent
                ),
                response_key="error.wrong_slot_type.customer_id",
                input_text=raw_text,
            )
        if decision.decision_kind == "invalid_expected_slot":
            return self._response(
                status=WorkflowStatus.IN_PROGRESS,
                intent=(
                    Intent.PIN_RECOVERY
                    if decision.intent == Intent.UNKNOWN
                    else decision.intent
                ),
                response_key="error.invalid_customer_id",
                input_text=raw_text,
            )
        return None

    def _validate_expected_transaction_id(
        self,
        raw_text: str,
        decision: LLMDecision,
    ) -> SupportResponse | None:
        if decision.decision_kind == "provide_expected_slot" and decision.transaction_id:
            return None
        if decision.decision_kind == "wrong_slot_type":
            return self._response(
                status=WorkflowStatus.IN_PROGRESS,
                intent=Intent.REFUND,
                response_key="error.wrong_slot_type.transaction_id",
                input_text=raw_text,
            )
        if decision.decision_kind == "invalid_expected_slot":
            return self._response(
                status=WorkflowStatus.IN_PROGRESS,
                intent=Intent.REFUND,
                response_key="error.invalid_transaction_id",
                input_text=raw_text,
            )
        return None

    def _validate_expected_vault_id(
        self,
        raw_text: str,
        decision: LLMDecision,
    ) -> SupportResponse | None:
        if decision.decision_kind == "provide_expected_slot" and decision.vault_id:
            return None
        if decision.decision_kind == "wrong_slot_type":
            return self._response(
                status=WorkflowStatus.IN_PROGRESS,
                intent=Intent.SAVINGS_VAULT,
                response_key="error.wrong_slot_type.vault_id",
                input_text=raw_text,
            )
        if decision.decision_kind == "invalid_expected_slot":
            return self._response(
                status=WorkflowStatus.IN_PROGRESS,
                intent=Intent.SAVINGS_VAULT,
                response_key="error.invalid_vault_id",
                input_text=raw_text,
            )
        return None

    def _merge_slots_from_decision(self, state: SessionState, decision: LLMDecision) -> None:
        if decision.customer_id:
            state.slots["customer_id"] = decision.customer_id
        if decision.transaction_id:
            state.slots["transaction_id"] = decision.transaction_id
        if decision.vault_id:
            state.slots["vault_id"] = decision.vault_id

    def _record_frame_fill(self, state: SessionState, decision: LLMDecision) -> None:
        frames = _frames_filled_by_decision(decision)
        if not frames:
            return
        state.frame_fills.append(TurnFrameFill(turn_index=state.turn_count, frames=frames))

    def _handle_confirmation_turn(
        self,
        state: SessionState,
        raw_text: str,
    ) -> SupportResponse | None:
        if state.pending_confirmation_intent is None:
            return None
        lower = raw_text.lower().strip()
        if lower in {"yes", "y", "confirm", "confirmed", "ok", "okay", "sure", "oui", "waaw"}:
            intent = state.pending_confirmation_intent
            state.pending_confirmation_intent = None
            return self._execute_confirmed_intent(state, intent)
        if lower in {"no", "n", "cancel", "stop", "nope", "non", "deedet"}:
            state.pending_confirmation_intent = None
            self._reset_active_context(state)
            return self._response(
                status=WorkflowStatus.IN_PROGRESS,
                intent=Intent.GREETING,
                response_key="menu.top_level",
                next_step="choose_topic",
            )
        state.pending_confirmation_intent = None
        return None

    def _execute_confirmed_intent(self, state: SessionState, intent: Intent) -> SupportResponse:
        state.last_outcome_status = None
        state.frame_fills = [fill for fill in state.frame_fills if intent not in fill.frames]
        state.frame_fills.append(
            TurnFrameFill(turn_index=state.turn_count, frames=[intent])
        )
        if intent == Intent.PIN_RECOVERY:
            return self._dispatch(
                state,
                Intent.PIN_RECOVERY,
                LLMDecision(intent=intent, confidence=1.0),
                "",
            )
        if intent == Intent.REFUND:
            return self._dispatch(
                state,
                Intent.REFUND,
                LLMDecision(intent=intent, confidence=1.0),
                "",
            )
        if intent == Intent.SAVINGS_VAULT:
            return self._dispatch(
                state,
                Intent.SAVINGS_VAULT,
                LLMDecision(intent=intent, confidence=1.0),
                "",
            )
        return self._response(
            status=WorkflowStatus.IN_PROGRESS,
            intent=Intent.GREETING,
            response_key="menu.top_level",
            next_step="choose_topic",
        )

    def _requires_confirmation(self, state: SessionState, intent: Intent) -> bool:
        contribution_turns = [
            fill.turn_index for fill in state.frame_fills if intent in fill.frames
        ]
        unique_turns = sorted(set(contribution_turns))
        if len(unique_turns) <= 1:
            return False
        low = unique_turns[0]
        high = unique_turns[-1]
        for fill in state.frame_fills:
            if low < fill.turn_index < high and intent not in fill.frames:
                return True
        return False

    def _ask_for_confirmation(self, state: SessionState, intent: Intent) -> SupportResponse:
        state.pending_confirmation_intent = intent
        state.workflow_step = f"confirm_{intent.value}"
        return self._response(
            status=WorkflowStatus.IN_PROGRESS,
            intent=intent,
            response_key="confirm.interrupted_frame_fill",
            intent_label=self.catalog.message(f"label.intent.{intent.value}"),
            frame_summary=_frame_summary(intent, state),
            next_step="confirm_action",
        )

    def _reset_active_context(self, state: SessionState) -> None:
        state.active_intent = Intent.UNKNOWN
        state.workflow_step = "start"
        state.slots.clear()
        state.pending_confirmation_intent = None
        state.last_outcome_status = None
        state.last_outcome_message = None

    def _response(
        self,
        *,
        status: WorkflowStatus,
        intent: Intent,
        response_key: str,
        next_step: str | None = None,
        backend_action: str | None = None,
        data: dict[str, str | int | float | bool | None] | None = None,
        **params: object,
    ) -> SupportResponse:
        message = render_message(self.catalog, response_key, **params)
        response = SupportResponse(
            status=status,
            message=message,
            intent=intent,
            next_step=next_step,
            backend_action=backend_action,
            data=data or {},
        )
        return attach_text_payload(response, locale=self.catalog.locale, response_key=response_key)

    def _save(
        self,
        state: SessionState,
        message: UserMessage,
        response: SupportResponse,
        extracted_fields: dict[str, object],
    ) -> None:
        state.last_outcome_status = response.status
        state.last_outcome_message = response.message
        state.history.append(ConversationTurn(role="user", text=message.text))
        state.history.append(ConversationTurn(role="assistant", text=response.message))
        if response.status != WorkflowStatus.IN_PROGRESS:
            state.workflow_step = response.status.value
        self.session_store.save(state)
        if self.event_logger is None:
            return
        fields = {
            "customer_id": _to_str(extracted_fields.get("customer_id")),
            "transaction_id": _to_str(extracted_fields.get("transaction_id")),
            "vault_id": _to_str(extracted_fields.get("vault_id")),
        }
        event = EventRecord(
            kind="turn",
            ts_utc=datetime.now(UTC).isoformat(),
            user_id=message.user_id,
            chat_id=message.chat_id,
            raw_text=message.text,
            input_type=message.content_type,
            input_languages=message.languages,
            input_metadata=message.metadata,
            intent=response.intent,
            workflow_step=state.workflow_step,
            extracted_fields=fields,
            backend_action=response.backend_action,
            outcome_status=response.status,
            outcome_message=response.message,
        )
        self.event_logger.append(event)


def _to_str(value: object) -> str | None:
    if value is None:
        return None
    return str(value)


def _contains_any(lower: str, phrases: list[str]) -> bool:
    return any(_phrase_in_text(lower, phrase.lower()) for phrase in phrases)


def _identifier_needs_confirmation(raw_text: str, extracted_id: str) -> bool:
    exact_pattern = re.compile(rf"\b{re.escape(extracted_id)}\b", re.IGNORECASE)
    if exact_pattern.search(raw_text):
        return False
    return extracted_id.lower() in raw_text.lower()


def _phrase_in_text(lower: str, phrase: str) -> bool:
    if " " in phrase or "'" in phrase:
        return phrase in lower
    return re.search(rf"\b{re.escape(phrase)}\b", lower) is not None


def _frames_filled_by_decision(decision: LLMDecision) -> list[Intent]:
    frames: list[Intent] = []
    if decision.customer_id:
        frames.extend([Intent.PIN_RECOVERY, Intent.SAVINGS_VAULT])
    if decision.transaction_id:
        frames.append(Intent.REFUND)
    if decision.vault_id:
        frames.append(Intent.SAVINGS_VAULT)
    unique_frames: list[Intent] = []
    for frame in frames:
        if frame not in unique_frames:
            unique_frames.append(frame)
    return unique_frames


def _frame_summary(intent: Intent, state: SessionState) -> str:
    if intent == Intent.PIN_RECOVERY:
        return f"customer_id={state.slots.get('customer_id')}"
    if intent == Intent.REFUND:
        return f"transaction_id={state.slots.get('transaction_id')}"
    if intent == Intent.SAVINGS_VAULT:
        return (
            f"customer_id={state.slots.get('customer_id')}, "
            f"vault_id={state.slots.get('vault_id')}"
        )
    return "start over"
