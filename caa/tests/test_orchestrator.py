import os
from pathlib import Path
from typing import cast

from caa.app import build_orchestrator
from caa.orchestrator import Orchestrator
from caa.schemas import UserMessage, WorkflowStatus


def _build_test_orchestrator(tmp_path: Path) -> Orchestrator:
    os.environ["CAA_ENGINE_VERSION"] = "v1"
    os.environ["CAA_DEFAULT_LOCALE"] = "en"
    os.environ["CAA_DISABLE_LLM"] = "1"
    os.environ["CAA_SQLITE_PATH"] = str(tmp_path / "test.sqlite3")
    return cast(Orchestrator, build_orchestrator())


def test_pin_recovery_flow(tmp_path: Path) -> None:
    orchestrator = _build_test_orchestrator(tmp_path)
    response = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="c1", text="I forgot my pin for CUST1001")
    )
    assert response.status == WorkflowStatus.COMPLETED
    assert "mock backend" in response.message
    assert "PIN reset started" in response.message


def test_greeting_returns_menu(tmp_path: Path) -> None:
    orchestrator = _build_test_orchestrator(tmp_path)
    response = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="hello-chat", text="Hello")
    )
    assert response.status == WorkflowStatus.IN_PROGRESS
    assert "PIN recovery" in response.message
    assert "Refunds" in response.message


def test_pin_recovery_continuation_uses_session_context(tmp_path: Path) -> None:
    orchestrator = _build_test_orchestrator(tmp_path)
    response1 = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="pin-chat", text="I forgot my pin")
    )
    assert response1.status == WorkflowStatus.IN_PROGRESS
    assert "customer ID" in response1.message

    response2 = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="pin-chat", text="CUST1001")
    )
    assert response2.status == WorkflowStatus.COMPLETED
    assert "mock backend" in response2.message


def test_pin_recovery_unknown_customer_is_specific(tmp_path: Path) -> None:
    orchestrator = _build_test_orchestrator(tmp_path)
    orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="pin-chat-unknown", text="I forgot my pin")
    )
    response2 = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="pin-chat-unknown", text="CUST101")
    )
    assert response2.status == WorkflowStatus.REFUSED
    assert "I did not find customer CUST101" in response2.message


def test_completed_pin_recovery_follow_up_is_contextual(tmp_path: Path) -> None:
    orchestrator = _build_test_orchestrator(tmp_path)
    orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="pin-chat-2", text="I forgot my pin")
    )
    orchestrator.handle_message(UserMessage(user_id="u1", chat_id="pin-chat-2", text="CUST1001"))
    response3 = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="pin-chat-2", text="What do I need to do next?")
    )
    assert response3.status == WorkflowStatus.COMPLETED
    assert "prototype using a mock backend" in response3.message


def test_completed_workflow_can_return_to_start_menu(tmp_path: Path) -> None:
    orchestrator = _build_test_orchestrator(tmp_path)
    orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="pin-chat-3", text="I forgot my pin")
    )
    orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="pin-chat-3", text="CUST1001")
    )
    response3 = orchestrator.handle_message(
        UserMessage(
            user_id="u1",
            chat_id="pin-chat-3",
            text="I need to do another thing",
        )
    )
    assert response3.status == WorkflowStatus.IN_PROGRESS
    assert "I can help with" in response3.message


def test_completed_workflow_help_can_return_to_menu(tmp_path: Path) -> None:
    orchestrator = _build_test_orchestrator(tmp_path)
    orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="pin-chat-5", text="I forgot my pin")
    )
    orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="pin-chat-5", text="CUST1001")
    )
    response3 = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="pin-chat-5", text="what else can I do")
    )
    assert response3.status == WorkflowStatus.IN_PROGRESS
    assert "I can help with" in response3.message


def test_completed_workflow_can_start_new_supported_task(tmp_path: Path) -> None:
    orchestrator = _build_test_orchestrator(tmp_path)
    orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="pin-chat-4", text="I forgot my pin")
    )
    orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="pin-chat-4", text="CUST1001")
    )
    response3 = orchestrator.handle_message(
        UserMessage(
            user_id="u1",
            chat_id="pin-chat-4",
            text="I need a refund for TXN2001",
        )
    )
    assert response3.intent.name == "REFUND"
    assert response3.status in {WorkflowStatus.COMPLETED, WorkflowStatus.IN_PROGRESS}


def test_garbled_transaction_id_triggers_confirmation(tmp_path: Path) -> None:
    orchestrator = _build_test_orchestrator(tmp_path)
    orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="refund-chat-1", text="I want a refund")
    )
    response2 = orchestrator.handle_message(
        UserMessage(
            user_id="u1",
            chat_id="refund-chat-1",
            text="TXN2001TXN2001TXN2001TXN2001",
        )
    )
    assert response2.status == WorkflowStatus.IN_PROGRESS
    assert "transaction ID" in response2.message


def test_v1_interrupted_frame_fill_currently_switches_to_refund(
    tmp_path: Path,
) -> None:
    orchestrator = _build_test_orchestrator(tmp_path)
    orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="vault-chat-2", text="unlock my vault")
    )
    orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="vault-chat-2", text="VAULT3001")
    )
    orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="vault-chat-2", text="I need a refund for TXN2001")
    )
    response4 = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="vault-chat-2", text="CUST1001")
    )
    assert response4.status == WorkflowStatus.COMPLETED
    assert "Refund request submitted" in response4.message


def test_refund_refusal(tmp_path: Path) -> None:
    orchestrator = _build_test_orchestrator(tmp_path)
    response = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="c2", text="I need a refund for TXN2002")
    )
    assert response.status == WorkflowStatus.REFUSED
    assert "not eligible" in response.message


def test_vault_unlock_success(tmp_path: Path) -> None:
    orchestrator = _build_test_orchestrator(tmp_path)
    response = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="c3", text="Unlock savings vault VAULT3001 for CUST1001")
    )
    assert response.status == WorkflowStatus.COMPLETED
    assert "unlocked" in response.message


def test_vault_request_without_id_keeps_task_intent(tmp_path: Path) -> None:
    orchestrator = _build_test_orchestrator(tmp_path)
    response = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="vault-chat", text="unlock my vault please")
    )
    assert response.status == WorkflowStatus.IN_PROGRESS
    assert "customer ID" in response.message


def test_general_info(tmp_path: Path) -> None:
    orchestrator = _build_test_orchestrator(tmp_path)
    response = orchestrator.handle_message(
        UserMessage(user_id="u1", chat_id="c4", text="How long does a refund take?")
    )
    assert response.status == WorkflowStatus.COMPLETED
    assert "Refund timing" in response.message
