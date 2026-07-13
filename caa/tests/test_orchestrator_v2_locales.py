import os
from json import loads
from pathlib import Path

import pytest

from caa.app import build_orchestrator
from caa.engines.v2.orchestrator import OrchestratorV2
from caa.i18n.catalog import LocaleCatalog, load_catalog
from caa.schemas import SupportResponse, UserMessage, WorkflowStatus

LOCALES = ["en", "fr", "wo"]


def _build_v2_orchestrator(tmp_path: Path, locale: str) -> OrchestratorV2:
    os.environ["CAA_ENGINE_VERSION"] = "v2"
    os.environ["CAA_DEFAULT_LOCALE"] = locale
    os.environ["CAA_DISABLE_LLM"] = "1"
    os.environ["CAA_SQLITE_PATH"] = str(tmp_path / f"test-{locale}.sqlite3")
    os.environ["CAA_LOCALES_PATH"] = str(
        Path(__file__).resolve().parents[1] / "data" / "locales"
    )
    orchestrator = build_orchestrator()
    assert isinstance(orchestrator, OrchestratorV2)
    return orchestrator


def _catalog(locale: str) -> LocaleCatalog:
    return load_catalog(
        Path(__file__).resolve().parents[1] / "data" / "locales",
        locale,
    )


def _assert_localized(response: SupportResponse, locale: str, key: str) -> None:
    assert response.locale == locale
    assert response.response_key == key
    assert response.items
    assert response.items[0].type == "text"
    assert response.items[0].languages == [locale]
    assert response.items[0].text == response.message


@pytest.mark.parametrize("locale", LOCALES)
def test_v2_greeting_returns_localized_menu(tmp_path: Path, locale: str) -> None:
    orchestrator = _build_v2_orchestrator(tmp_path, locale)
    catalog = _catalog(locale)
    response = orchestrator.handle_message(
        UserMessage(
            user_id="u1",
            chat_id=f"{locale}-hello",
            text=catalog.examples["greeting"],
        )
    )
    assert response.status == WorkflowStatus.IN_PROGRESS
    _assert_localized(response, locale, "menu.top_level")
    assert response.message == catalog.message("menu.top_level")


@pytest.mark.parametrize("locale", LOCALES)
def test_v2_pin_recovery_flow(tmp_path: Path, locale: str) -> None:
    orchestrator = _build_v2_orchestrator(tmp_path, locale)
    catalog = _catalog(locale)
    response1 = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id=f"{locale}-pin", text=catalog.examples["pin_recovery"])
    )
    assert response1.status == WorkflowStatus.IN_PROGRESS
    _assert_localized(response1, locale, "prompt.collect_customer_id.pin_recovery")
    response2 = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id=f"{locale}-pin", text="CUST1001")
    )
    assert response2.status == WorkflowStatus.COMPLETED
    _assert_localized(response2, locale, "success.pin_reset_started")


@pytest.mark.parametrize("locale", LOCALES)
def test_v2_pin_unknown_customer_specific(tmp_path: Path, locale: str) -> None:
    orchestrator = _build_v2_orchestrator(tmp_path, locale)
    catalog = _catalog(locale)
    orchestrator.handle_message(
        UserMessage(
            user_id="u1",
            chat_id=f"{locale}-pin-unknown",
            text=catalog.examples["pin_recovery"],
        )
    )
    response2 = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id=f"{locale}-pin-unknown", text="CUST101")
    )
    assert response2.status == WorkflowStatus.REFUSED
    _assert_localized(response2, locale, "error.customer_not_found")
    assert "CUST101" in response2.message


@pytest.mark.parametrize("locale", LOCALES)
def test_v2_completed_pin_follow_up_is_contextual(tmp_path: Path, locale: str) -> None:
    orchestrator = _build_v2_orchestrator(tmp_path, locale)
    catalog = _catalog(locale)
    orchestrator.handle_message(
        UserMessage(
            user_id="u1",
            chat_id=f"{locale}-pin-follow",
            text=catalog.examples["pin_recovery"],
        )
    )
    orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id=f"{locale}-pin-follow", text="CUST1001")
    )
    follow_up = {
        "en": "What do I need to do next?",
        "fr": "Que dois-je faire ensuite ?",
        "wo": "Lan laa wara def ci topp ?",
    }[locale]
    response3 = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id=f"{locale}-pin-follow", text=follow_up)
    )
    assert response3.status == WorkflowStatus.COMPLETED
    _assert_localized(response3, locale, "follow_up.pin_completed")


@pytest.mark.parametrize("locale", LOCALES)
def test_v2_completed_workflow_can_return_to_menu(tmp_path: Path, locale: str) -> None:
    orchestrator = _build_v2_orchestrator(tmp_path, locale)
    catalog = _catalog(locale)
    orchestrator.handle_message(
        UserMessage(
            user_id="u1",
            chat_id=f"{locale}-menu",
            text=catalog.examples["pin_recovery"],
        )
    )
    orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id=f"{locale}-menu", text="CUST1001")
    )
    menu_request = {
        "en": "what else can I do",
        "fr": "que puis-je faire",
        "wo": "lu ma mana def",
    }[locale]
    response3 = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id=f"{locale}-menu", text=menu_request)
    )
    assert response3.status == WorkflowStatus.IN_PROGRESS
    _assert_localized(response3, locale, "menu.top_level")


@pytest.mark.parametrize("locale", LOCALES)
def test_v2_refund_flow(tmp_path: Path, locale: str) -> None:
    orchestrator = _build_v2_orchestrator(tmp_path, locale)
    catalog = _catalog(locale)
    response1 = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id=f"{locale}-refund", text=catalog.examples["refund"])
    )
    assert response1.status == WorkflowStatus.COMPLETED
    _assert_localized(response1, locale, "success.refund_submitted")


@pytest.mark.parametrize("locale", LOCALES)
def test_v2_garbled_transaction_id_triggers_confirmation(tmp_path: Path, locale: str) -> None:
    orchestrator = _build_v2_orchestrator(tmp_path, locale)
    refund_prompt = {
        "en": "I want a refund",
        "fr": "Je veux un remboursement",
        "wo": "Damaa beegg remboursement",
    }[locale]
    orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id=f"{locale}-refund-garbled", text=refund_prompt)
    )
    response2 = orchestrator.handle_message(
        UserMessage(
            user_id="u1",
            chat_id=f"{locale}-refund-garbled",
            text="TXN2001TXN2001TXN2001TXN2001",
        )
    )
    assert response2.status == WorkflowStatus.IN_PROGRESS
    _assert_localized(response2, locale, "confirm.suspicious_identifier")


@pytest.mark.parametrize("locale", LOCALES)
def test_v2_refund_refusal(tmp_path: Path, locale: str) -> None:
    orchestrator = _build_v2_orchestrator(tmp_path, locale)
    refund_refusal = {
        "en": "I need a refund for TXN2002",
        "fr": "Je veux un remboursement pour TXN2002",
        "wo": "Damaa beegg remboursement bu TXN2002",
    }[locale]
    response = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id=f"{locale}-refund-refusal", text=refund_refusal)
    )
    assert response.status == WorkflowStatus.REFUSED
    _assert_localized(response, locale, "error.transaction_not_eligible")


@pytest.mark.parametrize("locale", LOCALES)
def test_v2_vault_unlock_success(tmp_path: Path, locale: str) -> None:
    orchestrator = _build_v2_orchestrator(tmp_path, locale)
    catalog = _catalog(locale)
    response = orchestrator.handle_message(
        UserMessage(
            user_id="u1",
            chat_id=f"{locale}-vault",
            text=f"{catalog.examples['savings_vault']} for CUST1001",
        )
    )
    assert response.status == WorkflowStatus.COMPLETED
    _assert_localized(response, locale, "success.vault_unlocked")


@pytest.mark.parametrize("locale", LOCALES)
def test_v2_vault_request_without_id_keeps_task_intent(tmp_path: Path, locale: str) -> None:
    orchestrator = _build_v2_orchestrator(tmp_path, locale)
    vault_request = {
        "en": "unlock my vault please",
        "fr": "debloque mon coffre s'il te plait",
        "wo": "ubbi sama coffre s'il te plait",
    }[locale]
    response = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id=f"{locale}-vault-no-id", text=vault_request)
    )
    assert response.status == WorkflowStatus.IN_PROGRESS
    _assert_localized(response, locale, "prompt.collect_customer_id.savings_vault")


def test_v2_vault_id_validation_uses_localized_response_key(tmp_path: Path) -> None:
    orchestrator = _build_v2_orchestrator(tmp_path, "en")
    orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="en-vault-id-validate", text="unlock my vault")
    )
    orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="en-vault-id-validate", text="CUST1001")
    )
    response = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="en-vault-id-validate", text="TXN2001")
    )
    assert response.status == WorkflowStatus.IN_PROGRESS
    _assert_localized(response, "en", "error.wrong_slot_type.vault_id")


def test_v2_interrupted_frame_fill_requires_confirmation(tmp_path: Path) -> None:
    orchestrator = _build_v2_orchestrator(tmp_path, "en")
    response1 = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="en-vault-confirm", text="unlock my vault please")
    )
    assert response1.response_key == "prompt.collect_customer_id.savings_vault"

    response2 = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="en-vault-confirm", text="VAULT3001")
    )
    assert response2.response_key == "error.wrong_slot_type.customer_id"

    response3 = orchestrator.handle_message(
        UserMessage(
            user_id="u1",
            chat_id="en-vault-confirm",
            text="I need a refund for TXN2001",
        )
    )
    assert response3.response_key == "error.wrong_slot_type.customer_id"

    response4 = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="en-vault-confirm", text="CUST1001")
    )
    assert response4.status == WorkflowStatus.IN_PROGRESS
    _assert_localized(response4, "en", "confirm.interrupted_frame_fill")

    response5 = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="en-vault-confirm", text="yes")
    )
    assert response5.status == WorkflowStatus.COMPLETED
    _assert_localized(response5, "en", "success.vault_unlocked")


def test_v2_voice_message_metadata_is_logged(tmp_path: Path) -> None:
    orchestrator = _build_v2_orchestrator(tmp_path, "fr")
    response = orchestrator.handle_message(
        UserMessage(
            user_id="u1",
            chat_id="fr-voice-pin",
            text="J'ai oublie mon code PIN",
            content_type="voice",
            languages=["fr"],
            metadata={
                "stt_language_code": "fr",
                "stt_confidence": 0.91,
                "source_message_id": 42,
            },
        )
    )
    assert response.status == WorkflowStatus.IN_PROGRESS
    _assert_localized(response, "fr", "prompt.collect_customer_id.pin_recovery")
    events_path = tmp_path / "test-fr.events.jsonl"
    lines = events_path.read_text(encoding="utf-8").splitlines()
    last_event = loads(lines[-1])
    assert last_event["input_type"] == "voice"
    assert last_event["input_languages"] == ["fr"]
    assert last_event["input_metadata"]["stt_language_code"] == "fr"


@pytest.mark.parametrize("locale", LOCALES)
def test_v2_general_info(tmp_path: Path, locale: str) -> None:
    orchestrator = _build_v2_orchestrator(tmp_path, locale)
    catalog = _catalog(locale)
    response = orchestrator.handle_message(
        UserMessage(
            user_id="u1",
            chat_id=f"{locale}-faq",
            text=catalog.examples["general_info"],
        )
    )
    assert response.status == WorkflowStatus.COMPLETED
    _assert_localized(response, locale, "faq.refund_timing")
