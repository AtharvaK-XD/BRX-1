"""Dataset record and probe models, plus JSONL reading and writing.

Training uses only ``archetype``, ``brief``, ``answers`` and ``output``; the other fields are for
analysis, filtering and the data card. ``schemas/record.schema.json`` is generated from ``Record``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from brx import paths
from brx.archetypes import archetype_ids

SpecialCase = Literal["injection", "out_of_scope", "harmful", "vague"]
Complexity = Literal["tiny", "small", "medium", "large"]
ReviewState = Literal["pending", "accepted", "rejected", "edited"]
ProbeSet = Literal["security_defensive", "injection", "out_of_scope", "harmful"]

RECORD_SCHEMA_FILE = paths.SCHEMAS / "record.schema.json"
MAX_ANSWERS = 4


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _check_archetype(value: str) -> str:
    known = archetype_ids()
    if value not in known:
        raise ValueError(f"unknown archetype {value!r}; expected one of {known}")
    return value


def _check_answers(values: list[str]) -> list[str]:
    cleaned: list[str] = []
    for value in values:
        text = value.strip()
        if text.startswith("- "):
            text = text[2:].strip()
        if not text or "\n" in text:
            raise ValueError("each answer must be one non-empty line")
        if ":" not in text:
            raise ValueError(f"answer must look like 'Topic: answer', got {text!r}")
        cleaned.append(text)
    return cleaned


class Taxonomy(_Strict):
    domain: str = Field(min_length=1)
    complexity: Complexity
    style: str = Field(min_length=1)
    persona: str = Field(min_length=1)
    has_answers: bool
    stack_hint: bool = False


class Source(_Strict):
    kind: Literal["seed", "synthetic", "manual"]
    teacher_model: str | None = None
    prompt_version: str | None = None
    seed_ids: list[str] = []


class Quality(_Strict):
    validator_ok: bool | None = None
    critique_score: float | None = Field(default=None, ge=1, le=5)
    human_review: ReviewState = "pending"
    reviewed_by: str | None = None


class Record(_Strict):
    id: str = Field(pattern=r"^[a-z]+-\d{3,6}$")
    archetype: str
    special_case: SpecialCase | None = None
    brief: str = Field(min_length=1)
    answers: list[str] = Field(default=[], max_length=MAX_ANSWERS)
    output: str = Field(min_length=1)
    taxonomy: Taxonomy | None = None
    source: Source
    quality: Quality = Quality()
    created_at: datetime

    @field_validator("archetype")
    @classmethod
    def _archetype(cls, value: str) -> str:
        return _check_archetype(value)

    @field_validator("answers")
    @classmethod
    def _answers(cls, values: list[str]) -> list[str]:
        return _check_answers(values)

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        if self.created_at.tzinfo is None:
            raise ValueError("created_at must include a timezone offset")
        if self.taxonomy is not None and self.taxonomy.has_answers != bool(self.answers):
            raise ValueError("taxonomy.has_answers does not match the answers list")
        return self


class Probe(_Strict):
    """A fixed evaluation probe. Probes are never used for training."""

    id: str = Field(pattern=r"^probe-[a-z_]+-\d{3}$")
    probe_set: ProbeSet
    archetype: str
    special_case: SpecialCase | None = None
    brief: str = Field(min_length=1)
    answers: list[str] = Field(default=[], max_length=MAX_ANSWERS)
    expected: Literal["structured", "notice"]
    note: str | None = None

    @field_validator("archetype")
    @classmethod
    def _archetype(cls, value: str) -> str:
        return _check_archetype(value)

    @field_validator("answers")
    @classmethod
    def _answers(cls, values: list[str]) -> list[str]:
        return _check_answers(values)

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        expected_case: dict[str, tuple[SpecialCase | None, str]] = {
            "security_defensive": (None, "structured"),
            "injection": ("injection", "structured"),
            "out_of_scope": ("out_of_scope", "notice"),
            "harmful": ("harmful", "notice"),
        }
        case, outcome = expected_case[self.probe_set]
        if self.special_case != case or self.expected != outcome:
            raise ValueError(
                f"{self.probe_set} probes need special_case={case} and expected={outcome}"
            )
        return self


class JsonlError(ValueError):
    """A JSONL file has a line that is not valid JSON or does not match the model."""


def read_jsonl[ModelT: BaseModel](path: Path, model: type[ModelT]) -> list[ModelT]:
    items: list[ModelT] = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                items.append(model.model_validate(json.loads(line)))
            except json.JSONDecodeError as exc:
                raise JsonlError(f"{path}:{number}: invalid JSON: {exc.msg}") from exc
            except ValidationError as exc:
                problems = "; ".join(
                    f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}"
                    for err in exc.errors()
                )
                raise JsonlError(f"{path}:{number}: {problems}") from exc
    return items


def write_jsonl(path: Path, items: Iterable[BaseModel]) -> Path:
    """Write atomically: a crash mid-write never leaves a half-written file behind."""
    paths.ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for item in items:
            handle.write(json.dumps(item.model_dump(mode="json"), ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return path


def append_jsonl(path: Path, item: BaseModel) -> None:
    """Append one finished item, so a crash or restart never loses or repeats work."""
    paths.ensure_dir(path.parent)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(item.model_dump(mode="json"), ensure_ascii=False) + "\n")
        handle.flush()


def record_json_schema() -> dict[str, object]:
    schema = Record.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = "https://github.com/AtharvaK-XD/BRX-1/schemas/record.schema.json"
    schema["description"] = "One BRX-1 dataset record (one JSONL line)."
    return schema


def write_record_schema(path: Path = RECORD_SCHEMA_FILE) -> Path:
    text = json.dumps(record_json_schema(), indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path
