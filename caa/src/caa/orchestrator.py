"""Legacy `v1` deterministic controller.

`v1` always calls `llm.py`, but it also contains its own phrase-matching and
repair logic, so some "intelligence" is split between the extractor and the
orchestrator in a way that is hard to reason about. This duplication is one of
the main reasons `v1` is preserved as a baseline rather than the preferred
architecture.
"""

from __future__ import annotations

from datetime import UTC, datetime

from caa.backend.mock_backend import MockBackend
from caa.llm import LLMClient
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
from caa.workflows.general_info import handle_general_info
from caa.workflows.greeting import handle_greeting
from caa.workflows.pin_recovery import handle_pin_recovery
from caa.workflows.refund import handle_refund
from caa.workflows.savings_vault import handle_savings_vault


class Orchestrator:
    def __init__(
        self,
        backend: MockBackend,
        llm: LLMClient,
        session_store: SessionStore,
        event_logger: EventLogger | None,
    ) -> None:
        self.backend = backend
        self.llm = llm
        self.session_store = session_store
        self.event_logger = event_logger

    def handle_message(self, message: UserMessage) -> SupportResponse:
        state = self.session_store.load(message.chat_id) or SessionState(
            user_id=message.user_id,
            chat_id=message.chat_id,
        )
        state.turn_count += 1

        if should_refuse(message.text):
            response = SupportResponse(
                status=WorkflowStatus.REFUSED,
                message=(
                    "I cannot help with requests that bypass verification "
                    "or access someone else's account."
                ),
                intent=Intent.UNKNOWN,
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

        reset_response = self._handle_completed_workflow_reset(state, message.text)
        if reset_response is not None:
            self._save(state, message, reset_response, {})
            return reset_response

        decision = self.llm.extract_decision(message.text, state)
        suspicious_id_response = self._handle_suspicious_identifier(
            state, message.text, decision
        )
        if suspicious_id_response is not None:
            self._save(state, message, suspicious_id_response, decision.model_dump())
            return suspicious_id_response
        self._merge_slots_from_decision(state, decision)
        self._record_frame_fill(state, decision)

        contextual = self._handle_contextual_follow_up(state, message.text, decision)
        if contextual is not None:
            self._save(state, message, contextual, decision.model_dump())
            return contextual

        effective_intent = (
            decision.intent
            if decision.intent != Intent.UNKNOWN
            else state.active_intent
        )
        if effective_intent == Intent.UNKNOWN and should_escalate(
            decision.intent, decision.confidence
        ):
            response = SupportResponse(
                status=WorkflowStatus.ESCALATED,
                message=(
                    "I could not confidently classify that request. "
                    "This prototype would hand the conversation to a human support agent."
                ),
                intent=decision.intent,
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
            return handle_greeting()
        if effective_intent == Intent.PIN_RECOVERY:
            state.workflow_step = "pin_recovery"
            if state.slots.get("customer_id") and self._requires_confirmation(
                state, Intent.PIN_RECOVERY
            ):
                return self._ask_for_confirmation(state, Intent.PIN_RECOVERY)
            response = handle_pin_recovery(self.backend, state.slots.get("customer_id"))
            if response.status == WorkflowStatus.REFUSED and "customer_id" in state.slots:
                state.slots.pop("customer_id", None)
            return response
        if effective_intent == Intent.REFUND:
            state.workflow_step = "refund"
            if state.slots.get("transaction_id") and self._requires_confirmation(
                state, Intent.REFUND
            ):
                return self._ask_for_confirmation(state, Intent.REFUND)
            response = handle_refund(self.backend, state.slots.get("transaction_id"))
            if response.status == WorkflowStatus.REFUSED and "transaction_id" in state.slots:
                state.slots.pop("transaction_id", None)
            return response
        if effective_intent == Intent.SAVINGS_VAULT:
            state.workflow_step = "savings_vault"
            if (
                state.slots.get("customer_id")
                and state.slots.get("vault_id")
                and self._requires_confirmation(state, Intent.SAVINGS_VAULT)
            ):
                return self._ask_for_confirmation(state, Intent.SAVINGS_VAULT)
            response = handle_savings_vault(
                self.backend,
                state.slots.get("customer_id"),
                state.slots.get("vault_id"),
            )
            if response.status == WorkflowStatus.REFUSED:
                state.slots.pop("vault_id", None)
            return response
        state.workflow_step = "general_info"
        return handle_general_info(self.backend, decision.free_text_question or raw_text)

    def _merge_slots_from_decision(
        self, state: SessionState, decision: LLMDecision
    ) -> None:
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
        state.frame_fills.append(
            TurnFrameFill(turn_index=state.turn_count, frames=frames)
        )

    def _handle_contextual_follow_up(
        self,
        state: SessionState,
        raw_text: str,
        decision: LLMDecision,
    ) -> SupportResponse | None:
        lower = raw_text.lower()
        help_phrases = ["why", "what do i need", "what next", "next", "help"]
        help_like = any(phrase in lower for phrase in help_phrases)
        if not help_like:
            return None
        if (
            state.active_intent == Intent.PIN_RECOVERY
            and state.last_outcome_status == WorkflowStatus.COMPLETED
        ):
            return SupportResponse(
                status=WorkflowStatus.COMPLETED,
                message=(
                    "This is a prototype using a mock backend. "
                    "I cannot reset a real PIN here. In a real system, the next step would be to "
                    "complete the verified PIN reset flow for your account."
                ),
                intent=Intent.PIN_RECOVERY,
            )
        if state.active_intent != Intent.UNKNOWN:
            return SupportResponse(
                status=WorkflowStatus.IN_PROGRESS,
                message=(
                    "This is a prototype. I am keeping the current support task in context, "
                    "but I do not yet have a richer follow-up explanation flow for this question."
                ),
                intent=state.active_intent,
            )
        return None

    def _handle_confirmation_turn(
        self, state: SessionState, raw_text: str
    ) -> SupportResponse | None:
        if state.pending_confirmation_intent is None:
            return None
        lower = raw_text.lower().strip()
        if lower in {"yes", "y", "confirm", "confirmed", "ok", "okay", "sure"}:
            intent = state.pending_confirmation_intent
            state.pending_confirmation_intent = None
            return self._execute_confirmed_intent(state, intent)
        if lower in {"no", "n", "cancel", "stop", "nope"}:
            state.pending_confirmation_intent = None
            self._reset_active_context(state)
            return handle_greeting()
        state.pending_confirmation_intent = None
        return None

    def _execute_confirmed_intent(
        self, state: SessionState, intent: Intent
    ) -> SupportResponse:
        if intent == Intent.PIN_RECOVERY:
            return handle_pin_recovery(self.backend, state.slots.get("customer_id"))
        if intent == Intent.REFUND:
            return handle_refund(self.backend, state.slots.get("transaction_id"))
        if intent == Intent.SAVINGS_VAULT:
            return handle_savings_vault(
                self.backend,
                state.slots.get("customer_id"),
                state.slots.get("vault_id"),
            )
        return handle_greeting()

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

    def _ask_for_confirmation(
        self, state: SessionState, intent: Intent
    ) -> SupportResponse:
        state.pending_confirmation_intent = intent
        state.workflow_step = f"confirm_{intent.value}"
        frame_summary = _frame_summary(intent, state)
        return SupportResponse(
            status=WorkflowStatus.IN_PROGRESS,
            message=(
                "I have enough information to continue, but another request type "
                "interrupted how this frame was filled. "
                f"Please confirm this {intent.value} request: {frame_summary}. "
                "Reply yes to continue."
            ),
            intent=intent,
            next_step="confirm_action",
        )

    def _handle_menu_request(
        self, state: SessionState, raw_text: str
    ) -> SupportResponse | None:
        lower = raw_text.lower().strip()
        if not _looks_like_menu_request(lower):
            return None
        self._reset_active_context(state)
        return handle_greeting()

    def _handle_completed_workflow_reset(
        self, state: SessionState, raw_text: str
    ) -> SupportResponse | None:
        lower = raw_text.lower()
        if state.last_outcome_status != WorkflowStatus.COMPLETED:
            return None
        if _looks_like_help_follow_up(lower):
            return None
        if _looks_like_new_topic_request(lower):
            self._reset_active_context(state)
            return handle_greeting()
        if _contains_task_signal(lower):
            self._reset_active_context(state)
        return None

    def _handle_suspicious_identifier(
        self,
        state: SessionState,
        raw_text: str,
        decision: LLMDecision,
    ) -> SupportResponse | None:
        checks = [
            ("customer ID", decision.customer_id, Intent.PIN_RECOVERY),
            ("transaction ID", decision.transaction_id, Intent.REFUND),
            ("vault ID", decision.vault_id, Intent.SAVINGS_VAULT),
        ]
        for label, extracted_id, fallback_intent in checks:
            if extracted_id and _identifier_needs_confirmation(raw_text, extracted_id):
                return SupportResponse(
                    status=WorkflowStatus.IN_PROGRESS,
                    message=(
                        f"I think you may mean {label} {extracted_id}, but I am not "
                        "confident because the text looks garbled. Please send just "
                        f"the exact {label}."
                    ),
                    intent=(
                        decision.intent
                        if decision.intent != Intent.UNKNOWN
                        else state.active_intent
                        if state.active_intent != Intent.UNKNOWN
                        else fallback_intent
                    ),
                    next_step=f"confirm_{label.lower().replace(' ', '_')}",
                )
        return None

    def _reset_active_context(self, state: SessionState) -> None:
        state.active_intent = Intent.UNKNOWN
        state.workflow_step = "start"
        state.slots.clear()
        state.pending_confirmation_intent = None
        state.last_outcome_status = None
        state.last_outcome_message = None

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


def _looks_like_help_follow_up(lower: str) -> bool:
    return any(
        phrase in lower
        for phrase in ["why", "what do i need", "what next", "next", "help", "explain"]
    )


def _looks_like_menu_request(lower: str) -> bool:
    return any(
        phrase in lower
        for phrase in [
            "what else can i do",
            "what can i do",
            "what can you do",
            "show help",
            "show menu",
            "menu",
            "options",
        ]
    ) or lower in {"help", "/help"}


def _looks_like_new_topic_request(lower: str) -> bool:
    return any(
        phrase in lower
        for phrase in [
            "another thing",
            "something else",
            "something wlse",
            "different issue",
            "different thing",
            "new question",
            "new issue",
            "start over",
            "reset",
        ]
    )


def _contains_task_signal(lower: str) -> bool:
    return any(
        signal in lower
        for signal in [
            "pin",
            "refund",
            "transaction",
            "vault",
            "unlock",
            "savings",
            "question",
            "help with",
        ]
    )


def _identifier_needs_confirmation(raw_text: str, extracted_id: str) -> bool:
    import re

    exact_pattern = re.compile(rf"\b{re.escape(extracted_id)}\b", re.IGNORECASE)
    if exact_pattern.search(raw_text):
        return False
    return extracted_id.lower() in raw_text.lower()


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
