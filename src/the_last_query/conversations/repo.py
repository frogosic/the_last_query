from abc import ABC, abstractmethod
from datetime import datetime
from uuid import UUID

from the_last_query.agent.signals import Signal
from the_last_query.conversations.models import SqlConversation, SqlConversationTurn


class SqlConversationRepository[ContextType](ABC):
    """Stored public questions and answers, scoped by caller."""

    @abstractmethod
    async def delete_idle_for_active_callers(self, ctx: ContextType, cutoff: datetime) -> None:
        """Drop conversations idle since cutoff when the caller is still active."""

    @abstractmethod
    async def get_by_client_session(
        self,
        ctx: ContextType,
        caller_id: UUID,
        client_session_id: str,
    ) -> SqlConversation | None:
        """Find the server conversation for this caller and client session."""

    @abstractmethod
    async def count_open(self, ctx: ContextType, caller_id: UUID) -> int:
        """Open conversations for one caller."""

    @abstractmethod
    async def count_turns(self, ctx: ContextType, conversation_id: UUID) -> int:
        """Turns already stored on one conversation."""

    @abstractmethod
    async def count_turns_since(self, ctx: ContextType, caller_id: UUID, since: datetime) -> int:
        """Audit turns for one caller after a timestamp. A deleted conversation still counts."""

    @abstractmethod
    async def create_conversation(
        self,
        ctx: ContextType,
        caller_id: UUID,
        client_session_id: str,
    ) -> SqlConversation:
        """Insert a server-owned conversation."""

    @abstractmethod
    async def touch(self, ctx: ContextType, conversation_id: UUID, at: datetime) -> None:
        """Move last_activity_at forward."""

    @abstractmethod
    async def lock_call_budget(self, ctx: ContextType, caller_id: UUID) -> None:
        """Serialize the call-cap check for one caller until this transaction ends."""

    @abstractmethod
    async def insert_audit_turn(
        self,
        ctx: ContextType,
        *,
        turn_id: UUID,
        conversation_id: UUID,
        caller_id: UUID,
        request_id: UUID,
        question: str | None,
        question_chars: int,
        answer: str | None,
        outcome: str,
        signal: str,
        stored_truncated: bool,
        created_at: datetime,
    ) -> SqlConversationTurn:
        """Insert the audit row that reserves a call. The live turn comes later."""

    @abstractmethod
    async def insert_live_turn(
        self,
        ctx: ContextType,
        *,
        turn_id: UUID,
        conversation_id: UUID,
        caller_id: UUID,
        request_id: UUID,
        question: str | None,
        question_chars: int,
        answer: str | None,
        outcome: str,
        signal: str,
        stored_truncated: bool,
    ) -> SqlConversationTurn:
        """Insert the live turn for a call whose audit row already exists."""

    @abstractmethod
    async def finish_audit_turn(
        self,
        ctx: ContextType,
        turn_id: UUID,
        *,
        answer: str | None,
        outcome: str,
        signal: str,
        stored_truncated: bool,
    ) -> None:
        """Write the outcome onto the reserved audit row. A completed row stays unchanged."""

    @abstractmethod
    async def get_audit_turn(self, ctx: ContextType, turn_id: UUID) -> SqlConversationTurn | None:
        """One audit turn by id."""

    @abstractmethod
    async def list_stale_reserved_turns(
        self,
        ctx: ContextType,
        caller_id: UUID,
        cutoff: datetime,
    ) -> list[SqlConversationTurn]:
        """Reserved audit turns older than cutoff. Accounting stays on these rows."""

    @abstractmethod
    async def insert_turn(
        self,
        ctx: ContextType,
        *,
        conversation_id: UUID,
        caller_id: UUID,
        request_id: UUID,
        question: str | None,
        question_chars: int,
        answer: str | None,
        outcome: str,
        signal: str,
        stored_truncated: bool,
    ) -> SqlConversationTurn:
        """Insert one public turn and copy it to the audit table."""

    @abstractmethod
    async def count_signals(
        self,
        ctx: ContextType,
        caller_id: UUID,
        signals: frozenset[Signal],
        since: datetime,
    ) -> int:
        """Count audit signals for one caller since a timestamp."""

    @abstractmethod
    async def list_conversations(self, ctx: ContextType, caller_id: UUID) -> list[SqlConversation]:
        """Conversations owned by one caller, newest activity first."""

    @abstractmethod
    async def get_conversation(self, ctx: ContextType, conversation_id: UUID) -> SqlConversation | None:
        """One conversation by its server id."""

    @abstractmethod
    async def list_turns(self, ctx: ContextType, conversation_id: UUID) -> list[SqlConversationTurn]:
        """Turns on one conversation, oldest first."""

    @abstractmethod
    async def fill_title(self, ctx: ContextType, conversation_id: UUID, title: str) -> None:
        """Set the title once. A title that is already set stays as it is."""

    @abstractmethod
    async def rename(
        self,
        ctx: ContextType,
        conversation_id: UUID,
        caller_id: UUID,
        title: str,
    ) -> SqlConversation | None:
        """Replace the title when this caller owns the conversation."""

    @abstractmethod
    async def delete_owned(self, ctx: ContextType, conversation_id: UUID, caller_id: UUID) -> bool:
        """Stamp the audit row and delete the live conversation this caller owns."""
