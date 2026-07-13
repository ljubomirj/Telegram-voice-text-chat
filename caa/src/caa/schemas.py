"""Shared Pydantic models for turns, sessions, responses, and event records.

The important recent change is that input modality now rides through the same
models as plain text: voice-origin turns are represented as text plus metadata,
not as a parallel audio-first workflow. That keeps the policy engine simple, but
it also means raw audio is currently outside the persisted model by design.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class Intent(str, Enum):
    GREETING = "greeting"
    PIN_RECOVERY = "pin_recovery"
    REFUND = "refund"
    SAVINGS_VAULT = "savings_vault"
    GENERAL_INFO = "general_info"
    UNKNOWN = "unknown"


class WorkflowStatus(str, Enum):
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    ESCALATED = "escalated"
    REFUSED = "refused"


class UserMessage(BaseModel):
    user_id: str
    chat_id: str
    text: str
    content_type: Literal["text", "voice"] = "text"
    languages: list[str] = Field(default_factory=list)
    metadata: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class ConversationTurn(BaseModel):
    role: Literal["user", "assistant"]
    text: str


class ContentItem(BaseModel):
    type: Literal["text", "voice"] = "text"
    text: str
    languages: list[str] = Field(default_factory=list)
    metadata: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class TurnFrameFill(BaseModel):
    turn_index: int
    frames: list[Intent]


class LLMDecision(BaseModel):
    intent: Intent
    confidence: float = Field(ge=0.0, le=1.0)
    state_schema: str | None = None
    decision_kind: str | None = None
    wrong_slot_type: str | None = None
    customer_id: str | None = None
    transaction_id: str | None = None
    vault_id: str | None = None
    free_text_question: str | None = None
    rationale: str | None = None


class SupportResponse(BaseModel):
    status: WorkflowStatus
    message: str
    intent: Intent
    next_step: str | None = None
    backend_action: str | None = None
    response_key: str | None = None
    locale: str | None = None
    items: list[ContentItem] = Field(default_factory=list)
    data: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class SessionState(BaseModel):
    user_id: str
    chat_id: str
    active_intent: Intent = Intent.UNKNOWN
    workflow_step: str = "start"
    slots: dict[str, str] = Field(default_factory=dict)
    history: list[ConversationTurn] = Field(default_factory=list)
    frame_fills: list[TurnFrameFill] = Field(default_factory=list)
    pending_confirmation_intent: Intent | None = None
    turn_count: int = 0
    last_outcome_status: WorkflowStatus | None = None
    last_outcome_message: str | None = None


class EventRecord(BaseModel):
    kind: Literal["turn"]
    ts_utc: str
    user_id: str
    chat_id: str
    raw_text: str
    input_type: Literal["text", "voice"] = "text"
    input_languages: list[str] = Field(default_factory=list)
    input_metadata: dict[str, str | int | float | bool | None] = Field(default_factory=dict)
    intent: Intent
    workflow_step: str
    extracted_fields: dict[str, str | None]
    backend_action: str | None
    outcome_status: WorkflowStatus
    outcome_message: str
