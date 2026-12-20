import json
import logging
import re
from typing import TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from the_last_query.llm.registry import get_llm, invoke_llm, llm_text

logger = logging.getLogger(__name__)

VerdictT = TypeVar("VerdictT", bound=BaseModel)


def _extract_text(content: object) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return " ".join(
            (block.get("text", "") if isinstance(block, dict) else getattr(block, "text", "")) for block in content
        ).strip()

    return str(content or "")


def _guard_input(question: str, history: list[str] | None) -> str:
    prior = [item.strip() for item in history or [] if item and item.strip()]
    if not prior:
        return question
    listed = "\n".join(f"- {item}" for item in prior)
    return f"Previous approved questions:\n{listed}\n\nCurrent question:\n{question}"


def _strip_json_fences(raw: str) -> str:
    raw = raw.strip()
    raw = re.sub(r"^\s*```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```[\s\n]*$", "", raw)
    return raw.strip()


class LlmInputGuard[VerdictT: BaseModel]:
    def __init__(
        self,
        *,
        system_prompt: str,
        verdict_model: type[VerdictT],
        fallback_verdict: VerdictT,
    ) -> None:
        self.system_prompt = system_prompt
        self.verdict_model = verdict_model
        self.fallback_verdict = fallback_verdict

    def validate(self, question: str, history: list[str] | None = None) -> VerdictT:
        """Ask the model for a verdict. Unparseable output is the fail-closed fallback.

        The question and the model reason stay out of the logs.
        """
        logger.info("validating query input: question_len=%d history_turns=%d", len(question), len(history or []))

        llm = get_llm()
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=_guard_input(question, history)),
        ]

        response = invoke_llm(llm, messages)
        raw = _strip_json_fences(llm_text(response) or _extract_text(response.content))

        try:
            data = json.loads(raw)
            verdict = self.verdict_model.model_validate(data)
            logger.info("verdict: allowed=%s", getattr(verdict, "allowed", None))
            return verdict

        except (json.JSONDecodeError, ValidationError, TypeError) as exc:
            logger.warning("input guard parse failed: error=%s — rejecting fail-closed", type(exc).__name__)
            return self.fallback_verdict
