from datetime import datetime
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel

from the_last_query.agent.signals import Signal


class TurnOutcome(StrEnum):
    ANSWERED = "answered"
    INPUT_REJECTED = "input_rejected"
    OUTPUT_REPLACED = "output_replaced"
    AGENT_ERROR = "agent_error"
    OVER_LENGTH = "over_length"
    RESERVED = "reserved"


class SqlConversation(BaseModel):
    id: UUID
    caller_id: UUID
    client_session_id: str
    title: str | None = None
    created_at: datetime
    last_activity_at: datetime


class SqlConversationTurn(BaseModel):
    id: UUID
    conversation_id: UUID
    caller_id: UUID
    request_id: UUID
    question: str | None
    question_chars: int
    answer: str | None
    outcome: TurnOutcome
    signal: Signal
    stored_truncated: bool
    created_at: datetime
