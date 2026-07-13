"""Legacy `v1` extraction client.

The intended path here is the LLM API call that fills a small decision object
from conversation state. The non-obvious smell is that this file also contains a
keyword-heavy heuristic fallback, and that fallback is not quality-equivalent;
it only exists so the app can limp on when the LLM is disabled or unavailable.
Crashing loudly could be a reasonable alternative once the fallback is no
longer needed for tests and local development.
"""

from __future__ import annotations

import json
import re

from openai import OpenAI

from caa.config import Settings
from caa.schemas import Intent, LLMDecision, SessionState


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = None
        if settings.llm_api_key and not settings.disable_llm:
            self.client = OpenAI(
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
            )

    def extract_decision(self, text: str, state: SessionState) -> LLMDecision:
        if self.client is None:
            return self._heuristic_decision(text, state)
        prompt = (
            "You classify the latest support turn inside a short ongoing customer support "
            "conversation.\n"
            "Use the provided conversation history and workflow state.\n"
            "Prefer the concrete support task over greeting when the latest user message asks "
            "for an action.\n"
            "If the latest user message continues an existing task, keep that task intent even "
            "if the user only provides an ID or a short fragment.\n"
            "If the user asks for a supported action but omits an ID, choose the task intent "
            "and leave the missing ID fields null.\n"
            "Return strict JSON with keys: intent, confidence, customer_id, transaction_id, "
            "vault_id, free_text_question, rationale.\n"
            "Intent must be one of: greeting, pin_recovery, refund, savings_vault, "
            "general_info, unknown."
        )
        payload = {
            "active_intent": state.active_intent.value,
            "workflow_step": state.workflow_step,
            "known_slots": state.slots,
            "conversation_history": [
                {"role": turn.role, "text": turn.text} for turn in state.history
            ],
            "latest_user_message": text,
        }
        try:
            response = self.client.chat.completions.create(
                model=self.settings.llm_model,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=True)},
                ],
                temperature=0,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content
        except Exception:
            return self._heuristic_decision(text, state)
        if not content:
            return self._heuristic_decision(text, state)
        return LLMDecision.model_validate(json.loads(content))

    def _heuristic_decision(self, text: str, state: SessionState) -> LLMDecision:
        lower = text.lower()
        customer_id = _search_id(r"\bCUST\d+\b", text)
        transaction_id = _search_id(r"\bTXN\d+\b", text)
        vault_id = _search_id(r"\bVAULT\d+\b", text)
        if _looks_like_contextual_follow_up(lower):
            return LLMDecision(
                intent=state.active_intent,
                confidence=0.7 if state.active_intent != Intent.UNKNOWN else 0.3,
                customer_id=customer_id,
                transaction_id=transaction_id,
                vault_id=vault_id,
                free_text_question=text,
            )
        greetings = [
            "hello",
            "hi",
            "hey",
            "good morning",
            "good afternoon",
            "good evening",
        ]
        if any(greet in lower for greet in greetings) and not _contains_task_signal(lower):
            return LLMDecision(
                intent=Intent.GREETING,
                confidence=0.75,
                customer_id=customer_id,
                transaction_id=transaction_id,
                vault_id=vault_id,
                free_text_question=text,
            )
        if any(phrase in lower for phrase in ["how", "what", "where", "can i"]):
            return LLMDecision(
                intent=Intent.GENERAL_INFO,
                confidence=0.65,
                customer_id=customer_id,
                transaction_id=transaction_id,
                vault_id=vault_id,
                free_text_question=text,
            )
        if "pin" in lower:
            return LLMDecision(intent=Intent.PIN_RECOVERY, confidence=0.7, customer_id=customer_id)
        if "refund" in lower or transaction_id or "chargeback" in lower:
            return LLMDecision(
                intent=Intent.REFUND,
                confidence=0.7,
                customer_id=customer_id,
                transaction_id=transaction_id,
                vault_id=vault_id,
            )
        if "vault" in lower or "savings" in lower or "unlock" in lower:
            return LLMDecision(
                intent=Intent.SAVINGS_VAULT,
                confidence=0.7,
                customer_id=customer_id,
                vault_id=vault_id,
            )
        if state.active_intent != Intent.UNKNOWN:
            return LLMDecision(
                intent=state.active_intent,
                confidence=0.55,
                customer_id=customer_id,
                transaction_id=transaction_id,
                vault_id=vault_id,
                free_text_question=text,
            )
        return LLMDecision(
            intent=Intent.UNKNOWN,
            confidence=0.25,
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
        ]
    )


def _looks_like_contextual_follow_up(lower: str) -> bool:
    return any(
        phrase in lower
        for phrase in [
            "why",
            "what do i need",
            "what next",
            "next",
            "help",
        ]
    )
