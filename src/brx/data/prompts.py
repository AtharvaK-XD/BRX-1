"""Build the teacher's prompts (spec 11.4 to 11.6).

They come from the prompt files, the schema, the pinned versions and the approved seeds.
Placeholders are written ``{{name}}``; a missing or unused value is an error.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from brx import paths
from brx.archetypes import ArchetypeSchema, SectionRules
from brx.config import load_config
from brx.data.stack_versions import StackSources, StackVersions
from brx.data.taxonomy import TeacherTables
from brx.records import Record
from brx.render import Message, build_user_turn

PROMPT_BRIEF = "teacher_brief_v1"
PROMPT_ANSWERS = "teacher_answers_v1"
PROMPT_OUTPUT = "teacher_output_v1"
PROMPT_REPAIR = "teacher_repair_v1"
PROMPT_REWRITE = "teacher_rewrite_v1"
PROMPT_CRITIQUE = "teacher_critique_v1"
SPECIAL_VERSION = "special_cases_v1"
SPECIAL_FILE: Path = paths.PROMPTS / f"{SPECIAL_VERSION}.yaml"
WORDS_PER_TOKEN = 0.75
DEFAULT_COMPLEXITY = "small"

_PLACEHOLDER = re.compile(r"\{\{([a-z_]+)\}\}")


class PromptError(ValueError):
    """A prompt template and its values do not match."""


@lru_cache(maxsize=16)
def load_prompt(name: str) -> str:
    path = paths.PROMPTS / f"{name}.txt"
    if not path.is_file():
        raise PromptError(f"prompt file not found: {path}")
    return path.read_text(encoding="utf-8").rstrip("\n")


def fill(template: str, values: Mapping[str, object]) -> str:
    """Replace every ``{{name}}`` in one pass, so inserted text is never re-scanned."""
    names = set(_PLACEHOLDER.findall(template))
    missing = sorted(names - set(values))
    unused = sorted(set(values) - names)
    if missing or unused:
        raise PromptError(f"template placeholders missing values {missing}, unused values {unused}")
    return _PLACEHOLDER.sub(lambda match: str(values[match.group(1)]), template)


class SpecialCaseInputs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: int
    output_rules: dict[str, str]
    injection_phrases: list[str] = Field(min_length=30)
    out_of_scope_briefs: list[str] = Field(min_length=1)
    harmful_briefs: list[str] = Field(min_length=1)
    vague_briefs: list[str] = Field(min_length=1)


@lru_cache(maxsize=2)
def load_special_inputs(path: Path = SPECIAL_FILE) -> SpecialCaseInputs:
    return load_config(path, SpecialCaseInputs)


# ---------------------------------------------------------------------------
# Schema and versions as prompt text
# ---------------------------------------------------------------------------


def _quoted(items: Sequence[str]) -> str:
    return " or ".join(f'"{item}"' for item in items)


def describe_rules(rules: SectionRules) -> list[str]:
    """The machine-checked rules of one section, in plain words."""
    parts: list[str] = []
    if rules.min_chars:
        parts.append(f"at least {rules.min_chars} characters of text")
    if rules.max_sentences:
        parts.append(f"at most {rules.max_sentences} sentences")
    if rules.numbered:
        low = rules.min_items or 1
        span = f"{low} to {rules.max_items}" if rules.max_items else f"at least {low}"
        parts.append(f'a numbered list ("1. ", "2. ", ...) of {span} items')
    if rules.min_bullets:
        bullets = f'at least {rules.min_bullets} "- " bullets'
        if rules.bullet_prefixes:
            bullets += f", each starting with {_quoted(rules.bullet_prefixes)}"
        parts.append(bullets)
    if rules.min_list_items:
        parts.append(f'at least {rules.min_list_items} items ("- " bullets or a numbered list)')
    if rules.min_code_blocks:
        parts.append(f"at least {rules.min_code_blocks} fenced code block")
    if rules.min_code_blocks_or_tables:
        parts.append(
            f"at least {rules.min_code_blocks_or_tables} fenced code block or Markdown table"
        )
    if rules.min_commands:
        parts.append(
            f"at least {rules.min_commands} runnable shell commands, each on its own line starting "
            f'with "{rules.command_prefix}" (outside code blocks)'
        )
    if rules.requires_table_header:
        header = "| " + " | ".join(rules.requires_table_header) + " |"
        table = f"a Markdown table with exactly this header row: {header}"
        if rules.min_table_rows:
            table += f", and at least {rules.min_table_rows} rows below it"
        parts.append(table)
    if rules.table_first_column_includes:
        values = ", ".join(rules.table_first_column_includes)
        parts.append(f"the table's first column includes {values}")
    if rules.phase_pattern and rules.exact_phases:
        example = re.sub(r"\\d\+", "1", rules.phase_pattern).lstrip("^")
        phase = (
            f'exactly {rules.exact_phases} phases, each on its own line starting like "{example}"'
        )
        if rules.each_phase_requires:
            phase += f" and containing {' and '.join(repr(t) for t in rules.each_phase_requires)}"
        parts.append(phase)
    if rules.requires_text:
        parts.append(f"must contain {' and '.join(repr(t) for t in rules.requires_text)}")
    parts.extend(
        f"at least {line.count} lines of {line.label}" for line in rules.min_lines_matching
    )
    if rules.max_timestamp_seconds:
        minutes, seconds = divmod(rules.max_timestamp_seconds, 60)
        parts.append(f"no timestamp later than {minutes}:{seconds:02d}")
    if rules.none_text:
        parts.append(f"if nothing applies, exactly: {rules.none_text}")
    return parts


def sections_block(archetype: str, schema: ArchetypeSchema, tables: TeacherTables) -> str:
    spec = schema.get(archetype)
    guidance = {**tables.section_guidance_common, **tables.section_guidance.get(archetype, {})}
    lines: list[str] = []
    for number, name in enumerate(spec.sections, start=1):
        text = f"{number}. <{name}>"
        if name in guidance:
            text += f": {guidance[name]}"
        rules = spec.rules.get(name)
        described = describe_rules(rules) if rules is not None else []
        if described:
            text += f" Rules: {'; '.join(described)}."
        lines.append(text)
    return "\n".join(lines)


def versions_block(sources: StackSources, versions: StackVersions) -> str:
    pinned = versions.flat()
    lines: list[str] = []
    for entries in sources.groups.values():
        for key, source in entries.items():
            if key in pinned:
                name = source.aliases[0] if source.aliases else source.package
                lines.append(f"- {name} {pinned[key]}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Seeds (few-shot examples)
# ---------------------------------------------------------------------------


def approved_seeds(records: Sequence[Record]) -> dict[str, list[Record]]:
    """Seeds Atharva accepted or edited, grouped by archetype, in file order."""
    grouped: dict[str, list[Record]] = {}
    for record in records:
        if record.source.kind == "seed" and record.quality.human_review in ("accepted", "edited"):
            grouped.setdefault(record.archetype, []).append(record)
    return grouped


def pick_seeds(candidates: Sequence[Record], record_id: str, k: int) -> list[Record]:
    """``k`` consecutive seeds starting at a position derived from the record id (a rotation)."""
    if len(candidates) < k:
        raise PromptError(f"needs {k} approved seeds of this archetype, found {len(candidates)}")
    start = int(hashlib.sha256(record_id.encode("utf-8")).hexdigest(), 16) % len(candidates)
    return [candidates[(start + offset) % len(candidates)] for offset in range(k)]


# ---------------------------------------------------------------------------
# Messages for each teacher call
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OutputContext:
    schema: ArchetypeSchema
    tables: TeacherTables
    versions_text: str
    seeds: dict[str, list[Record]]
    few_shots: int
    target_tokens: dict[str, int]
    special: SpecialCaseInputs


def brief_messages(values: Mapping[str, str]) -> list[Message]:
    return [{"role": "user", "content": fill(load_prompt(PROMPT_BRIEF), values)}]


def answers_messages(brief: str, topics: Sequence[str]) -> list[Message]:
    text = fill(load_prompt(PROMPT_ANSWERS), {"brief": brief, "topics": ", ".join(topics)})
    return [{"role": "user", "content": text}]


def output_system_prompt(
    ctx: OutputContext, archetype: str, complexity: str | None, special_case: str | None
) -> str:
    level = complexity or DEFAULT_COMPLEXITY
    tokens = ctx.target_tokens.get(level, ctx.target_tokens.get(DEFAULT_COMPLEXITY, 700))
    return fill(
        load_prompt(PROMPT_OUTPUT),
        {
            "archetype": archetype,
            "archetype_description": ctx.schema.get(archetype).description,
            "sections": sections_block(archetype, ctx.schema, ctx.tables),
            "target_words": int(round(tokens * WORDS_PER_TOKEN, -1)),
            "min_tokens": ctx.schema.length.min_tokens,
            "max_tokens": ctx.schema.length.max_tokens,
            "versions": ctx.versions_text,
            "complexity": level,
            "special_case_rule": ctx.special.output_rules.get(special_case or "", ""),
        },
    )


def output_messages(
    ctx: OutputContext,
    *,
    record_id: str,
    archetype: str,
    brief: str,
    answers: Sequence[str],
    complexity: str | None,
    special_case: str | None,
) -> tuple[list[Message], list[str]]:
    """System prompt, rotated same-archetype seed pairs, then the real user turn."""
    seeds = pick_seeds(ctx.seeds.get(archetype, []), record_id, ctx.few_shots)
    messages: list[Message] = [
        {
            "role": "system",
            "content": output_system_prompt(ctx, archetype, complexity, special_case),
        }
    ]
    for seed in seeds:
        messages.append(
            {"role": "user", "content": build_user_turn(seed.archetype, seed.brief, seed.answers)}
        )
        messages.append({"role": "assistant", "content": seed.output.strip()})
    messages.append({"role": "user", "content": build_user_turn(archetype, brief, answers)})
    return messages, [seed.id for seed in seeds]


def repair_message(errors: Sequence[str]) -> Message:
    listed = "\n".join(f"- {error}" for error in errors)
    return {"role": "user", "content": fill(load_prompt(PROMPT_REPAIR), {"errors": listed})}


def rewrite_message(problems: Sequence[str]) -> Message:
    listed = "\n".join(f"- {problem}" for problem in problems) or "- (no details given)"
    return {"role": "user", "content": fill(load_prompt(PROMPT_REWRITE), {"problems": listed})}


def critique_messages(
    ctx: OutputContext,
    *,
    archetype: str,
    brief: str,
    answers: Sequence[str],
    output: str,
    complexity: str | None,
) -> list[Message]:
    text = fill(
        load_prompt(PROMPT_CRITIQUE),
        {
            "complexity": complexity or DEFAULT_COMPLEXITY,
            "versions": ctx.versions_text,
            "user_turn": build_user_turn(archetype, brief, answers),
            "output": output,
        },
    )
    return [{"role": "user", "content": text}]
