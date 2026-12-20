from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from the_last_query.conversations.models import SqlConversationTurn, TurnOutcome

APPROVED_OUTCOMES = frozenset({TurnOutcome.ANSWERED, TurnOutcome.OUTPUT_REPLACED})
MAX_CONTEXT_TURNS = 8
MAX_CONTEXT_CHARS = 8000


def history_from_turns(
    turns: list[SqlConversationTurn],
    *,
    max_turns: int = MAX_CONTEXT_TURNS,
    max_chars: int = MAX_CONTEXT_CHARS,
) -> list[BaseMessage]:
    """Rebuild bounded model context from approved live turns. Audit rows are not used."""
    approved = [turn for turn in turns if turn.outcome in APPROVED_OUTCOMES and turn.question and turn.answer]
    selected = approved[-max_turns:]
    messages: list[BaseMessage] = []
    used = 0
    for turn in reversed(selected):
        question = turn.question or ""
        answer = turn.answer or ""
        cost = len(question) + len(answer)
        if messages and used + cost > max_chars:
            break
        messages[0:0] = [HumanMessage(content=question), AIMessage(content=answer)]
        used += cost
    return messages
