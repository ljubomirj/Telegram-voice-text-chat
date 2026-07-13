import logging
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from caa.config import load_settings
from caa.engines.v2.llm import LLMClientV2, _response_formats
from caa.i18n.catalog import load_catalog
from caa.schemas import Intent, SessionState

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FakeCompletions:
    def __init__(self, results: list[str | Exception]) -> None:
        self.results = results
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=result))]
        )


def _client_with_results(
    results: list[str | Exception],
    *,
    base_url: str = "https://opencode.ai/zen/go/v1",
) -> tuple[LLMClientV2, FakeCompletions]:
    settings = replace(
        load_settings(PROJECT_ROOT),
        llm_api_key="test-key",  # pragma: allowlist secret
        llm_model="test-model",
        llm_base_url=base_url,
        disable_llm=False,
    )
    catalog = load_catalog(settings.locales_path, "en")
    client = LLMClientV2(settings, catalog)
    completions = FakeCompletions(results)
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    client.client = cast(Any, fake_client)
    return client, completions


@pytest.mark.parametrize(
    "malformed_response",
    [
        '{"decision_kind":"start_task","confidence":0.9,"missing_slots":[]}',
        '{"decision_kind":"start_task","intent":"refund"}',
        (
            '{"decision_kind":"start_task","intent":"refund","confidence":0.9,'
            '"unexpected":"value"}'
        ),
        '{"decision_kind":"start_task","intent":"unknown","confidence":0.9}',
    ],
)
def test_malformed_model_decision_is_rejected_and_uses_heuristic(
    malformed_response: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, completions = _client_with_results([malformed_response])

    with caplog.at_level(logging.WARNING):
        decision = client.extract_decision(
            "I want a refund",
            SessionState(user_id="u1", chat_id="c1"),
        )

    assert decision.intent == Intent.REFUND
    assert decision.decision_kind == "start_task"
    assert decision.confidence == 0.7
    assert len(completions.calls) == 1
    assert "LLM validation error model=test-model" in caplog.text
    assert "reason=all_model_attempts_failed" in caplog.text


def test_valid_model_decision_is_used_and_contract_is_explicit(
    caplog: pytest.LogCaptureFixture,
) -> None:
    response = (
        '{"decision_kind":"start_task","intent":"refund","confidence":0.95,'
        '"wrong_slot_type":null,"customer_id":null,"transaction_id":null,'
        '"vault_id":null,"free_text_question":null,"rationale":"clear request"}'
    )
    client, completions = _client_with_results([response])

    with caplog.at_level(logging.INFO):
        decision = client.extract_decision(
            "I want a refund",
            SessionState(user_id="u1", chat_id="c1"),
        )

    assert decision.intent == Intent.REFUND
    assert decision.confidence == 0.95
    assert "source=model model=test-model" in caplog.text
    system_prompt = completions.calls[0]["messages"][0]["content"]
    assert "All keys are required" in system_prompt
    assert "decision_kind, intent, confidence" in system_prompt
    assert "Do not add keys and do not rename keys" in system_prompt


def test_provider_error_is_logged_before_heuristic_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, _ = _client_with_results([RuntimeError("provider unavailable")])

    with caplog.at_level(logging.WARNING):
        decision = client.extract_decision(
            "Hello",
            SessionState(user_id="u1", chat_id="c1"),
        )

    assert decision.intent == Intent.GREETING
    assert "LLM provider error model=test-model" in caplog.text
    assert "RuntimeError: provider unavailable" in caplog.text
    assert "source=heuristic model=test-model" in caplog.text


def test_opencode_go_uses_json_object_only() -> None:
    formats = _response_formats(
        base_url="https://opencode.ai/zen/go/v1",
        schema_name="start",
        schema={"type": "object"},
    )

    assert formats == [{"type": "json_object"}]


def test_schema_capable_provider_keeps_json_schema_then_json_object() -> None:
    formats = _response_formats(
        base_url="https://example.test/v1",
        schema_name="start",
        schema={"type": "object"},
    )

    assert [item["type"] for item in formats] == ["json_schema", "json_object"]
    assert formats[0]["json_schema"]["strict"] is True
