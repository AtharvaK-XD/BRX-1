"""Typed access to ``schemas/archetypes.yaml``: the single definition of BRX-1's output format."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from brx import paths
from brx.config import load_config

ARCHETYPES_FILE: Path = paths.SCHEMAS / "archetypes.yaml"
NOTICE_SECTION = "notice"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LinePattern(_Strict):
    pattern: str
    count: int = Field(ge=1)
    label: str


class SectionRules(_Strict):
    min_chars: int | None = Field(default=None, ge=1)
    max_sentences: int | None = Field(default=None, ge=1)
    numbered: bool = False
    min_items: int | None = Field(default=None, ge=1)
    max_items: int | None = Field(default=None, ge=1)
    min_bullets: int | None = Field(default=None, ge=1)
    bullet_prefixes: list[str] | None = None
    min_list_items: int | None = Field(default=None, ge=1)
    min_code_blocks: int | None = Field(default=None, ge=1)
    min_code_blocks_or_tables: int | None = Field(default=None, ge=1)
    min_commands: int | None = Field(default=None, ge=1)
    command_prefix: str = "$ "
    requires_text: list[str] = []
    requires_table_header: list[str] | None = None
    min_table_rows: int | None = Field(default=None, ge=1)
    table_first_column_includes: list[str] | None = None
    phase_pattern: str | None = None
    exact_phases: int | None = Field(default=None, ge=1)
    each_phase_requires: list[str] = []
    min_lines_matching: list[LinePattern] = []
    max_timestamp_seconds: int | None = Field(default=None, ge=1)
    none_text: str | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.exact_phases is not None and self.phase_pattern is None:
            raise ValueError("exact_phases needs phase_pattern")
        if (
            self.min_items is not None
            and self.max_items is not None
            and self.min_items > self.max_items
        ):
            raise ValueError("min_items is larger than max_items")
        for pattern in [self.phase_pattern or "", *(p.pattern for p in self.min_lines_matching)]:
            re.compile(pattern)
        return self


class ArchetypeSpec(_Strict):
    description: str
    sections: list[str] = Field(min_length=1)
    rules: dict[str, SectionRules] = {}

    @model_validator(mode="after")
    def _check(self) -> Self:
        if len(set(self.sections)) != len(self.sections):
            raise ValueError("duplicate section names")
        if self.sections[1:2] != ["assumptions"]:
            raise ValueError("assumptions must be the second section")
        unknown = set(self.rules) - set(self.sections)
        if unknown:
            raise ValueError(f"rules for sections not in this archetype: {sorted(unknown)}")
        return self


class NoticeSpec(_Strict):
    sections: list[str] = [NOTICE_SECTION]
    messages: dict[str, str]


class LengthSpec(_Strict):
    min_tokens: int = Field(ge=1)
    max_tokens: int = Field(ge=1)


class ChecksSpec(_Strict):
    fluff_phrases: list[str]
    placeholder_patterns: list[str]
    placeholder_exempt_sections: list[str] = []
    negation_pattern: str

    @model_validator(mode="after")
    def _compile(self) -> Self:
        for pattern in [*self.placeholder_patterns, self.negation_pattern]:
            re.compile(pattern)
        return self


class ArchetypeSchema(_Strict):
    version: int
    length: LengthSpec
    special_cases: dict[str, NoticeSpec]
    checks: ChecksSpec
    common_rules: dict[str, Any] | None = None
    archetypes: dict[str, ArchetypeSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if NOTICE_SECTION not in self.special_cases:
            raise ValueError("special_cases.notice is required")
        if self.length.min_tokens >= self.length.max_tokens:
            raise ValueError("length.min_tokens must be below length.max_tokens")
        return self

    @property
    def notice(self) -> NoticeSpec:
        return self.special_cases[NOTICE_SECTION]

    def known_sections(self) -> set[str]:
        names = {name for spec in self.archetypes.values() for name in spec.sections}
        return names | set(self.notice.sections)

    def get(self, archetype: str) -> ArchetypeSpec:
        try:
            return self.archetypes[archetype]
        except KeyError as exc:
            raise KeyError(
                f"Unknown archetype {archetype!r}; expected one of {sorted(self.archetypes)}"
            ) from exc


@lru_cache(maxsize=4)
def load_schema(path: Path = ARCHETYPES_FILE) -> ArchetypeSchema:
    return load_config(path, ArchetypeSchema)


def archetype_ids(path: Path = ARCHETYPES_FILE) -> list[str]:
    return list(load_schema(path).archetypes)
