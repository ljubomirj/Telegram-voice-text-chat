"""Locale-aware `v2` extraction client.

The primary path uses state-specific prompts plus structured outputs to return a
small decision object, not free text. The fallback path is still heuristic and
bag-of-words driven; it exists to keep local tests and offline work running, but
it is materially weaker than the intended LLM path and should not silently grow
into the main policy mechanism.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from openai import OpenAI
from pydantic import ValidationError

from caa.config import Settings
from caa.engines.v2.decision_schemas import (
    StateSchemaName,
    model_for_schema,
    prompt_key_for_schema,
    schema_name_for_state,
    to_llm_decision,
)
from caa.i18n.catalog import LocaleCatalog
from caa.schemas import Intent, LLMDecision, SessionState

logger = logging.getLogger(__name__)

_DECISION_KINDS: dict[StateSchemaName, tuple[str, ...]] = {
    "start": (
        "greeting",
        "start_task",
        "menu_request",
        "help_follow_up",
        "general_info",
        "unknown",
    ),
    "collect_customer_id": (
        "provide_expected_slot",
        "wrong_slot_type",
        "invalid_expected_slot",
        "menu_request",
        "help_follow_up",
        "general_info",
        "unknown",
    ),
    "collect_transaction_id": (
        "provide_expected_slot",
        "wrong_slot_type",
        "invalid_expected_slot",
        "menu_request",
        "help_follow_up",
        "general_info",
        "unknown",
    ),
    "collect_vault_id": (
        "provide_expected_slot",
        "wrong_slot_type",
        "invalid_expected_slot",
        "menu_request",
        "help_follow_up",
        "general_info",
        "unknown",
    ),
    "completed_follow_up": (
        "menu_request",
        "help_follow_up",
        "start_task",
        "general_info",
        "unknown",
    ),
}

_INTENT_VALUES = tuple(intent.value for intent in Intent)
_OUTPUT_KEYS = (
    "decision_kind",
    "intent",
    "confidence",
    "wrong_slot_type",
    "customer_id",
    "transaction_id",
    "vault_id",
    "free_text_question",
    "rationale",
)


class LLMClientV2:
    def __init__(self, settings: Settings, catalog: LocaleCatalog) -> None:
        self.settings = settings
        self.catalog = catalog
        self.client = None
        if settings.llm_api_key and not settings.disable_llm:
            self.client = OpenAI(
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
            )

    def extract_decision(self, text: str, state: SessionState) -> LLMDecision:
        schema_name = schema_name_for_state(state)
        if self.client is None:
            logger.info(
                "LLM decision source=heuristic schema=%s reason=client_unavailable",
                schema_name,
            )
            return self._heuristic_decision(text, state, schema_name)
        payload = {
            "active_intent": state.active_intent.value,
            "known_slots": state.slots,
            "workflow_step": state.workflow_step,
            "last_outcome_status": (
                state.last_outcome_status.value if state.last_outcome_status else None
            ),
            "conversation_history": [
                {"role": turn.role, "text": turn.text} for turn in state.history
            ],
            "latest_user_message": text,
            "locale": self.catalog.locale,
            "state_schema": schema_name,
        }
        prompt_key = prompt_key_for_schema(schema_name)
        model = model_for_schema(schema_name)
        system_prompt = "\n\n".join(
            (self.catalog.prompt(prompt_key), _output_contract(schema_name))
        )
        response_formats = _response_formats(
            base_url=self.settings.llm_base_url,
            schema_name=schema_name,
            schema=model.model_json_schema(),
        )
        for response_format in response_formats:
            format_name = str(response_format["type"])
            logger.info(
                "LLM request model=%s schema=%s format=%s",
                self.settings.llm_model,
                schema_name,
                format_name,
            )
            try:
                completion_client: Any = self.client.chat.completions
                response = completion_client.create(
                    model=self.settings.llm_model,
                    messages=[
                        {
                            "role": "system",
                            "content": system_prompt,
                        },
                        {
                            "role": "user",
                            "content": json.dumps(payload, ensure_ascii=True),
                        },
                    ],
                    temperature=0,
                    response_format=response_format,
                )
            except Exception as exc:
                logger.warning(
                    "LLM provider error model=%s schema=%s format=%s error=%s: %s",
                    self.settings.llm_model,
                    schema_name,
                    format_name,
                    type(exc).__name__,
                    exc,
                )
                continue
            content = response.choices[0].message.content
            if not content:
                logger.warning(
                    "LLM empty response model=%s schema=%s format=%s",
                    self.settings.llm_model,
                    schema_name,
                    format_name,
                )
                continue
            try:
                raw_decision = json.loads(content)
            except json.JSONDecodeError as exc:
                logger.warning(
                    "LLM JSON parse error model=%s schema=%s format=%s error=%s",
                    self.settings.llm_model,
                    schema_name,
                    format_name,
                    exc,
                )
                continue
            try:
                parsed = model.model_validate(raw_decision)
            except ValidationError as exc:
                response_keys = (
                    sorted(str(key) for key in raw_decision)
                    if isinstance(raw_decision, dict)
                    else [type(raw_decision).__name__]
                )
                logger.warning(
                    "LLM validation error model=%s schema=%s format=%s "
                    "response_keys=%s error=%s",
                    self.settings.llm_model,
                    schema_name,
                    format_name,
                    response_keys,
                    exc,
                )
                continue
            decision = to_llm_decision(parsed, schema_name)
            logger.info(
                "LLM decision source=model model=%s schema=%s format=%s "
                "decision_kind=%s intent=%s confidence=%.3f",
                self.settings.llm_model,
                schema_name,
                format_name,
                decision.decision_kind,
                decision.intent.value,
                decision.confidence,
            )
            return decision
        logger.warning(
            "LLM decision source=heuristic model=%s schema=%s "
            "reason=all_model_attempts_failed",
            self.settings.llm_model,
            schema_name,
        )
        return self._heuristic_decision(text, state, schema_name)

    def _heuristic_decision(
        self,
        text: str,
        state: SessionState,
        schema_name: StateSchemaName,
    ) -> LLMDecision:
        lower = text.lower()
        customer_id = _search_id(r"CUST\d+", text)
        transaction_id = _search_id(r"TXN\d+", text)
        vault_id = _search_id(r"VAULT\d+", text)

        if schema_name == "collect_customer_id":
            if customer_id:
                return LLMDecision(
                    intent=state.active_intent,
                    confidence=0.8,
                    state_schema=schema_name,
                    decision_kind="provide_expected_slot",
                    customer_id=customer_id,
                )
            if transaction_id:
                return LLMDecision(
                    intent=state.active_intent,
                    confidence=0.7,
                    state_schema=schema_name,
                    decision_kind="wrong_slot_type",
                    wrong_slot_type="transaction_id",
                    transaction_id=transaction_id,
                )
            if vault_id:
                return LLMDecision(
                    intent=state.active_intent,
                    confidence=0.7,
                    state_schema=schema_name,
                    decision_kind="wrong_slot_type",
                    wrong_slot_type="vault_id",
                    vault_id=vault_id,
                )
            if _contains_any(lower, self.catalog.signal_list("menu_requests")):
                return LLMDecision(
                    intent=Intent.GREETING,
                    confidence=0.75,
                    state_schema=schema_name,
                    decision_kind="menu_request",
                )
            if _contains_any(lower, self.catalog.signal_list("help_follow_up")):
                return LLMDecision(
                    intent=state.active_intent,
                    confidence=0.7,
                    state_schema=schema_name,
                    decision_kind="help_follow_up",
                    free_text_question=text,
                )
            if _looks_like_general_info_question(
                lower, self.catalog.signal_list("general_info")
            ):
                return LLMDecision(
                    intent=Intent.GENERAL_INFO,
                    confidence=0.6,
                    state_schema=schema_name,
                    decision_kind="general_info",
                    free_text_question=text,
                )
            if raw_looks_like_customer_id(lower, text):
                return LLMDecision(
                    intent=state.active_intent,
                    confidence=0.6,
                    state_schema=schema_name,
                    decision_kind="invalid_expected_slot",
                    free_text_question=text,
                )
            return LLMDecision(
                intent=state.active_intent,
                confidence=0.4,
                state_schema=schema_name,
                decision_kind="unknown",
                free_text_question=text,
            )

        if schema_name == "collect_transaction_id":
            if transaction_id:
                return LLMDecision(
                    intent=state.active_intent,
                    confidence=0.8,
                    state_schema=schema_name,
                    decision_kind="provide_expected_slot",
                    transaction_id=transaction_id,
                )
            if customer_id:
                return LLMDecision(
                    intent=state.active_intent,
                    confidence=0.7,
                    state_schema=schema_name,
                    decision_kind="wrong_slot_type",
                    wrong_slot_type="customer_id",
                    customer_id=customer_id,
                )
            if vault_id:
                return LLMDecision(
                    intent=state.active_intent,
                    confidence=0.7,
                    state_schema=schema_name,
                    decision_kind="wrong_slot_type",
                    wrong_slot_type="vault_id",
                    vault_id=vault_id,
                )
            if _contains_any(lower, self.catalog.signal_list("menu_requests")):
                return LLMDecision(
                    intent=Intent.GREETING,
                    confidence=0.75,
                    state_schema=schema_name,
                    decision_kind="menu_request",
                )
            if _contains_any(lower, self.catalog.signal_list("help_follow_up")):
                return LLMDecision(
                    intent=state.active_intent,
                    confidence=0.7,
                    state_schema=schema_name,
                    decision_kind="help_follow_up",
                    free_text_question=text,
                )
            if _looks_like_general_info_question(
                lower, self.catalog.signal_list("general_info")
            ):
                return LLMDecision(
                    intent=Intent.GENERAL_INFO,
                    confidence=0.6,
                    state_schema=schema_name,
                    decision_kind="general_info",
                    free_text_question=text,
                )
            if raw_looks_like_transaction_id(lower, text):
                return LLMDecision(
                    intent=state.active_intent,
                    confidence=0.6,
                    state_schema=schema_name,
                    decision_kind="invalid_expected_slot",
                    free_text_question=text,
                )
            return LLMDecision(
                intent=state.active_intent,
                confidence=0.4,
                state_schema=schema_name,
                decision_kind="unknown",
                free_text_question=text,
            )

        if schema_name == "collect_vault_id":
            if vault_id:
                return LLMDecision(
                    intent=state.active_intent,
                    confidence=0.8,
                    state_schema=schema_name,
                    decision_kind="provide_expected_slot",
                    vault_id=vault_id,
                )
            if customer_id:
                return LLMDecision(
                    intent=state.active_intent,
                    confidence=0.7,
                    state_schema=schema_name,
                    decision_kind="wrong_slot_type",
                    wrong_slot_type="customer_id",
                    customer_id=customer_id,
                )
            if transaction_id:
                return LLMDecision(
                    intent=state.active_intent,
                    confidence=0.7,
                    state_schema=schema_name,
                    decision_kind="wrong_slot_type",
                    wrong_slot_type="transaction_id",
                    transaction_id=transaction_id,
                )
            if _contains_any(lower, self.catalog.signal_list("menu_requests")):
                return LLMDecision(
                    intent=Intent.GREETING,
                    confidence=0.75,
                    state_schema=schema_name,
                    decision_kind="menu_request",
                )
            if _contains_any(lower, self.catalog.signal_list("help_follow_up")):
                return LLMDecision(
                    intent=state.active_intent,
                    confidence=0.7,
                    state_schema=schema_name,
                    decision_kind="help_follow_up",
                    free_text_question=text,
                )
            if _looks_like_general_info_question(
                lower, self.catalog.signal_list("general_info")
            ):
                return LLMDecision(
                    intent=Intent.GENERAL_INFO,
                    confidence=0.6,
                    state_schema=schema_name,
                    decision_kind="general_info",
                    free_text_question=text,
                )
            if raw_looks_like_vault_id(lower, text):
                return LLMDecision(
                    intent=state.active_intent,
                    confidence=0.6,
                    state_schema=schema_name,
                    decision_kind="invalid_expected_slot",
                    free_text_question=text,
                )
            return LLMDecision(
                intent=state.active_intent,
                confidence=0.4,
                state_schema=schema_name,
                decision_kind="unknown",
                free_text_question=text,
            )

        if schema_name == "completed_follow_up":
            if _contains_any(lower, self.catalog.signal_list("menu_requests")):
                return LLMDecision(
                    intent=Intent.GREETING,
                    confidence=0.75,
                    state_schema=schema_name,
                    decision_kind="menu_request",
                )
            if _contains_any(lower, self.catalog.signal_list("help_follow_up")):
                return LLMDecision(
                    intent=state.active_intent,
                    confidence=0.7,
                    state_schema=schema_name,
                    decision_kind="help_follow_up",
                    free_text_question=text,
                )
            if _contains_any(lower, self.catalog.signal_list("pin_recovery")):
                return LLMDecision(
                    intent=Intent.PIN_RECOVERY,
                    confidence=0.7,
                    state_schema=schema_name,
                    decision_kind="start_task",
                    customer_id=customer_id,
                )
            if _contains_any(lower, self.catalog.signal_list("refund")) or transaction_id:
                return LLMDecision(
                    intent=Intent.REFUND,
                    confidence=0.7,
                    state_schema=schema_name,
                    decision_kind="start_task",
                    transaction_id=transaction_id,
                )
            if _contains_any(lower, self.catalog.signal_list("savings_vault")):
                return LLMDecision(
                    intent=Intent.SAVINGS_VAULT,
                    confidence=0.7,
                    state_schema=schema_name,
                    decision_kind="start_task",
                    customer_id=customer_id,
                    vault_id=vault_id,
                )
            if _looks_like_general_info_question(
                lower, self.catalog.signal_list("general_info")
            ):
                return LLMDecision(
                    intent=Intent.GENERAL_INFO,
                    confidence=0.6,
                    state_schema=schema_name,
                    decision_kind="general_info",
                    free_text_question=text,
                )
            return LLMDecision(
                intent=state.active_intent,
                confidence=0.4,
                state_schema=schema_name,
                decision_kind="unknown",
                free_text_question=text,
            )

        if _contains_any(lower, self.catalog.signal_list("menu_requests")):
            return LLMDecision(
                intent=Intent.GREETING,
                confidence=0.75,
                state_schema=schema_name,
                decision_kind="menu_request",
            )
        if _contains_any(lower, self.catalog.signal_list("help_follow_up")):
            return LLMDecision(
                intent=state.active_intent,
                confidence=0.7 if state.active_intent != Intent.UNKNOWN else 0.3,
                state_schema=schema_name,
                decision_kind="help_follow_up",
                customer_id=customer_id,
                transaction_id=transaction_id,
                vault_id=vault_id,
                free_text_question=text,
            )
        if _contains_any(lower, self.catalog.signal_list("greetings")) and not _contains_any(
            lower, self.catalog.signal_list("task_signals")
        ):
            return LLMDecision(
                intent=Intent.GREETING,
                confidence=0.75,
                state_schema=schema_name,
                decision_kind="greeting",
                free_text_question=text,
            )
        if _looks_like_general_info_question(lower, self.catalog.signal_list("general_info")):
            return LLMDecision(
                intent=Intent.GENERAL_INFO,
                confidence=0.65,
                state_schema=schema_name,
                decision_kind="general_info",
                customer_id=customer_id,
                transaction_id=transaction_id,
                vault_id=vault_id,
                free_text_question=text,
            )
        if _contains_any(lower, self.catalog.signal_list("pin_recovery")):
            return LLMDecision(
                intent=Intent.PIN_RECOVERY,
                confidence=0.7,
                state_schema=schema_name,
                decision_kind="start_task",
                customer_id=customer_id,
                free_text_question=text,
            )
        if _contains_any(lower, self.catalog.signal_list("refund")) or transaction_id:
            return LLMDecision(
                intent=Intent.REFUND,
                confidence=0.7,
                state_schema=schema_name,
                decision_kind="start_task",
                customer_id=customer_id,
                transaction_id=transaction_id,
                vault_id=vault_id,
                free_text_question=text,
            )
        if _contains_any(lower, self.catalog.signal_list("savings_vault")):
            return LLMDecision(
                intent=Intent.SAVINGS_VAULT,
                confidence=0.7,
                state_schema=schema_name,
                decision_kind="start_task",
                customer_id=customer_id,
                vault_id=vault_id,
                free_text_question=text,
            )
        return LLMDecision(
            intent=Intent.UNKNOWN,
            confidence=0.25,
            state_schema=schema_name,
            decision_kind="unknown",
            customer_id=customer_id,
            transaction_id=transaction_id,
            vault_id=vault_id,
            free_text_question=text,
        )


def _search_id(pattern: str, text: str) -> str | None:
    match = re.search(pattern, text)
    if not match:
        return None
    return match.group(0)


def _output_contract(schema_name: StateSchemaName) -> str:
    return (
        "Return exactly one JSON object with exactly these keys: "
        f"{', '.join(_OUTPUT_KEYS)}. "
        "All keys are required. Use null for unavailable optional values. "
        f"decision_kind must be one of: {', '.join(_DECISION_KINDS[schema_name])}. "
        f"intent must be one of: {', '.join(_INTENT_VALUES)}. "
        "confidence must be a number from 0 to 1. "
        "For start_task, intent must be pin_recovery, refund, or savings_vault. "
        "For greeting, intent must be greeting. "
        "For general_info, intent must be general_info. "
        "Do not add keys and do not rename keys."
    )


def _response_formats(
    *,
    base_url: str,
    schema_name: StateSchemaName,
    schema: dict[str, Any],
) -> list[dict[str, Any]]:
    json_object = {"type": "json_object"}
    if "opencode.ai/zen/go" in base_url.lower():
        return [json_object]
    return [
        {
            "type": "json_schema",
            "json_schema": {
                "name": f"caa_{schema_name}_decision",
                "strict": True,
                "schema": schema,
            },
        },
        json_object,
    ]


def _contains_any(lower: str, phrases: list[str]) -> bool:
    return any(_phrase_in_text(lower, phrase.lower()) for phrase in phrases)


def _phrase_in_text(lower: str, phrase: str) -> bool:
    if " " in phrase or "'" in phrase:
        return phrase in lower
    return re.search(rf"\b{re.escape(phrase)}\b", lower) is not None


def _looks_like_general_info_question(lower: str, question_signals: list[str]) -> bool:
    stripped = lower.strip()
    if "?" in stripped and _contains_any(stripped, question_signals):
        return True
    return any(stripped.startswith(signal.lower()) for signal in question_signals)


def raw_looks_like_customer_id(lower: str, raw_text: str) -> bool:
    return raw_text.strip().upper().startswith("CUST") or "cust" in lower


def raw_looks_like_transaction_id(lower: str, raw_text: str) -> bool:
    return raw_text.strip().upper().startswith("TXN") or "txn" in lower


def raw_looks_like_vault_id(lower: str, raw_text: str) -> bool:
    return raw_text.strip().upper().startswith("VAULT") or "vault" in lower
