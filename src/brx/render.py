"""The only place BRX-1's user turn and chat messages are built (spec 4.3, 4.6 and 9.5).

Training, evaluation and export all call these functions, so the prompt format cannot drift.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Protocol, TypedDict

from brx import paths
from brx.archetypes import archetype_ids

OPEN_DELIMITER = "<<<"
CLOSE_DELIMITER = ">>>"
MAX_ANSWERS = 4

Role = Literal["system", "user", "assistant"]


class Message(TypedDict):
    role: Role
    content: str


class RenderError(ValueError):
    """The inputs cannot be rendered into a valid user turn."""


class ChatTokenizer(Protocol):
    def apply_chat_template(self, conversation: list[dict[str, str]], **kwargs: Any) -> Any: ...


class _RecordLike(Protocol):
    archetype: str
    brief: str
    answers: list[str]
    output: str


@lru_cache(maxsize=2)
def load_system_prompt(path: Path = paths.SYSTEM_PROMPT) -> str:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise RenderError(f"system prompt file is empty: {path}")
    return text


def _clean_brief(brief: str) -> str:
    text = brief.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if not text.strip():
        raise RenderError("brief is empty")
    for line in text.split("\n"):
        if line.strip() in (OPEN_DELIMITER, CLOSE_DELIMITER):
            raise RenderError(
                f"brief contains a line that is only {line.strip()!r}, which would break the "
                "BRIEF delimiters"
            )
    return text


def _clean_answers(answers: Sequence[str]) -> list[str]:
    if len(answers) > MAX_ANSWERS:
        raise RenderError(f"at most {MAX_ANSWERS} answers are allowed, got {len(answers)}")
    cleaned: list[str] = []
    for answer in answers:
        text = answer.strip()
        if text.startswith("- "):
            text = text[2:].strip()
        if not text or "\n" in text or "\r" in text:
            raise RenderError("each answer must be one non-empty line")
        cleaned.append(text)
    return cleaned


def build_user_turn(archetype: str, brief: str, answers: Sequence[str] = ()) -> str:
    """Build the user message in the exact spec 4.3 layout."""
    known = archetype_ids()
    if archetype not in known:
        raise RenderError(f"unknown archetype {archetype!r}; expected one of {known}")
    lines = [f"ARCHETYPE: {archetype}", "BRIEF:", OPEN_DELIMITER, _clean_brief(brief)]
    lines.append(CLOSE_DELIMITER)
    cleaned = _clean_answers(answers)
    if cleaned:
        lines.append("ANSWERS:")
        lines.extend(f"- {answer}" for answer in cleaned)
    return "\n".join(lines)


def build_messages(
    archetype: str,
    brief: str,
    answers: Sequence[str] = (),
    output: str | None = None,
    *,
    fold_system: bool = False,
    system_prompt: str | None = None,
) -> list[Message]:
    """System, user and (if ``output`` is given) assistant messages.

    ``fold_system`` puts the system prompt at the start of the user turn, word for word, for base
    models whose chat template has no system role (spec 4.6).
    """
    system = system_prompt if system_prompt is not None else load_system_prompt()
    user = build_user_turn(archetype, brief, answers)
    messages: list[Message]
    if fold_system:
        messages = [{"role": "user", "content": f"{system}\n\n{user}"}]
    else:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if output is not None:
        if not output.strip():
            raise RenderError("assistant output is empty")
        messages.append({"role": "assistant", "content": output.strip()})
    return messages


def record_messages(
    record: _RecordLike, *, with_output: bool = True, fold_system: bool = False
) -> list[Message]:
    """Turn a dataset record into chat messages. Only archetype, brief, answers and output count."""
    return build_messages(
        record.archetype,
        record.brief,
        record.answers,
        record.output if with_output else None,
        fold_system=fold_system,
    )


def apply_chat_template(
    tokenizer: ChatTokenizer,
    messages: Sequence[Message],
    *,
    add_generation_prompt: bool,
    **kwargs: Any,
) -> str:
    """Render messages to text with the model's own chat template (never tokenized here)."""
    rendered = tokenizer.apply_chat_template(
        [dict(m) for m in messages],
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        **kwargs,
    )
    if not isinstance(rendered, str):
        raise RenderError("chat template did not return text")
    return rendered
