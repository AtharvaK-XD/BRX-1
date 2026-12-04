"""Validate one BRX-1 output against ``schemas/archetypes.yaml``.

Checks run in the order of spec section 9.2: text outside sections, tag structure, section order,
per-section rules, filler phrases, placeholders, length, and the special-case ``<notice>`` rule.
Generated text is only parsed, never executed.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel

from brx.archetypes import NOTICE_SECTION, ArchetypeSchema, SectionRules, load_schema

TokenCounter = Callable[[str], int]

NOTICE_CASES = ("out_of_scope", "harmful")
SPECIAL_CASES = ("injection", "out_of_scope", "harmful", "vague")

_OPEN_TAG = re.compile(r"<([a-z_]+)>")
_FENCE = re.compile(r"^\s*```")
_NUMBERED = re.compile(r"^(\d+)\.\s+\S")
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)")
_TIMESTAMP = re.compile(r"\b(\d+):(\d{2})\b")
_TABLE_SEPARATOR = re.compile(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?$")


class ValidationResult(BaseModel):
    ok: bool
    errors: list[str]
    warnings: list[str]
    sections_found: list[str]
    token_count: int
    token_method: str


@dataclass(frozen=True)
class Section:
    name: str
    body: str
    line: int


def chars_div4(text: str) -> int:
    """Fast token estimate used until the base model's tokenizer is chosen (Phase 4)."""
    return math.ceil(len(text) / 4)


def _line_of(text: str, index: int) -> int:
    return text.count("\n", 0, index) + 1


def _snippet(text: str, limit: int = 40) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[:limit] + "..."


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------


def parse_sections(text: str, known: set[str]) -> tuple[list[Section], list[str]]:
    """Split the output into top-level ``<name>...</name>`` sections.

    Tags are recognised only at the top level, so placeholders such as ``<vpa>`` inside a section's
    content are left alone. A known section tag opening inside another section is a nesting error.
    """
    sections: list[Section] = []
    errors: list[str] = []
    pos = 0
    length = len(text)
    while True:
        while pos < length and text[pos].isspace():
            pos += 1
        if pos >= length:
            break
        match = _OPEN_TAG.match(text, pos)
        if match is None:
            where = "before the first section" if not sections else "after the last section"
            end_tag = text.find("<", pos + 1)
            stray = text[pos : end_tag if end_tag != -1 else length]
            if sections and end_tag != -1:
                where = f"between sections (after </{sections[-1].name}>)"
            errors.append(f"text outside sections {where}: '{_snippet(stray)}'")
            if end_tag == -1:
                break
            pos = end_tag
            continue
        name = match.group(1)
        closing = f"</{name}>"
        close_at = text.find(closing, match.end())
        if close_at == -1:
            errors.append(f"section <{name}> is never closed (line {_line_of(text, pos)})")
            break
        body = text[match.end() : close_at]
        nested = [n for n in _OPEN_TAG.findall(body) if n in known and n != name]
        if nested:
            errors.append(f"section <{nested[0]}> is nested inside <{name}>")
        if name not in known:
            errors.append(f"unknown section <{name}>")
        sections.append(Section(name=name, body=body, line=_line_of(text, pos)))
        pos = close_at + len(closing)
    return sections, errors


def check_order(found: list[str], expected: list[str], archetype: str) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for name in found:
        if name in seen:
            errors.append(f"duplicate section: {name}")
        seen.add(name)
    for name in found:
        if name not in expected and name != NOTICE_SECTION:
            errors.append(f"section not allowed for {archetype}: {name}")
    errors.extend(f"missing section: {name}" for name in expected if name not in seen)
    present = [name for name in dict.fromkeys(found) if name in expected]
    wanted = [name for name in expected if name in present]
    if present != wanted:
        errors.append(f"sections out of order: got {present}, expected {wanted}")
    return errors


# ---------------------------------------------------------------------------
# Section content helpers
# ---------------------------------------------------------------------------


def split_code(body: str) -> tuple[list[str], int, bool]:
    """Return (prose lines outside code fences, number of closed code blocks, unclosed flag)."""
    prose: list[str] = []
    blocks = 0
    inside = False
    for line in body.splitlines():
        if _FENCE.match(line):
            if inside:
                blocks += 1
            inside = not inside
            continue
        if not inside:
            prose.append(line.rstrip())
    return prose, blocks, inside


def _cells(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip().strip("`").strip() for cell in stripped.split("|")]


@dataclass(frozen=True)
class Table:
    header: list[str]
    rows: list[list[str]]


def find_tables(prose: list[str]) -> list[Table]:
    tables: list[Table] = []
    index = 0
    while index < len(prose) - 1:
        line, following = prose[index].strip(), prose[index + 1].strip()
        if line.startswith("|") and _TABLE_SEPARATOR.match(following):
            header = _cells(line)
            rows: list[list[str]] = []
            index += 2
            while index < len(prose) and prose[index].strip().startswith("|"):
                rows.append(_cells(prose[index]))
                index += 1
            tables.append(Table(header=header, rows=rows))
        else:
            index += 1
    return tables


def check_section_rules(name: str, body: str, rules: SectionRules) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    prose, blocks, unclosed = split_code(body)
    if unclosed:
        errors.append(f"{name}: unclosed code block")
    content = [line for line in prose if line.strip()]
    prose_text = "\n".join(content)
    bullets = [line.strip() for line in content if line.strip().startswith("- ")]
    numbered = [line.strip() for line in content if _NUMBERED.match(line.strip())]
    tables = find_tables(prose)

    if not body.strip():
        errors.append(f"{name}: section is empty")
        return errors, warnings

    if rules.min_chars is not None and len(prose_text) < rules.min_chars:
        errors.append(f"{name}: needs at least {rules.min_chars} characters of text")
    if rules.max_sentences is not None:
        sentences = len(_SENTENCE_END.findall(prose_text)) or 1
        if sentences > rules.max_sentences:
            errors.append(f"{name}: {sentences} sentences, at most {rules.max_sentences} allowed")

    if rules.numbered:
        count = len(numbered)
        if rules.min_items is not None and count < rules.min_items:
            errors.append(f"{name}: {count} numbered items, needs at least {rules.min_items}")
        if rules.max_items is not None and count > rules.max_items:
            errors.append(f"{name}: {count} numbered items, at most {rules.max_items} allowed")
        numbers = [int(_NUMBERED.match(item).group(1)) for item in numbered]  # type: ignore[union-attr]
        if numbers and numbers != list(range(1, len(numbers) + 1)):
            warnings.append(f"{name}: numbering is not 1..{len(numbers)}")

    if rules.min_bullets is not None and len(bullets) < rules.min_bullets:
        errors.append(f"{name}: {len(bullets)} bullets, needs at least {rules.min_bullets}")
    if rules.bullet_prefixes:
        bad = [b for b in bullets if not b.startswith(tuple(rules.bullet_prefixes))]
        for bullet in bad:
            allowed = " or ".join(f"'{p}'" for p in rules.bullet_prefixes)
            errors.append(f"{name}: bullet must start with {allowed}: '{_snippet(bullet)}'")
    if rules.min_list_items is not None and len(bullets) + len(numbered) < rules.min_list_items:
        errors.append(f"{name}: needs at least {rules.min_list_items} list items")

    if rules.min_code_blocks is not None and blocks < rules.min_code_blocks:
        errors.append(f"{name}: needs at least {rules.min_code_blocks} fenced code block(s)")
    if (
        rules.min_code_blocks_or_tables is not None
        and blocks + len(tables) < rules.min_code_blocks_or_tables
    ):
        errors.append(f"{name}: needs a fenced code block or a Markdown table")

    if rules.min_commands is not None:
        commands = [
            line
            for line in content
            if line.startswith(rules.command_prefix) and line[len(rules.command_prefix) :].strip()
        ]
        if len(commands) < rules.min_commands:
            errors.append(
                f"{name}: {len(commands)} '{rules.command_prefix.strip()}' commands, "
                f"needs at least {rules.min_commands}"
            )

    errors.extend(
        f"{name}: must contain '{text}'" for text in rules.requires_text if text not in body
    )

    if rules.requires_table_header is not None:
        wanted = [cell.lower() for cell in rules.requires_table_header]
        match = next((t for t in tables if [c.lower() for c in t.header] == wanted), None)
        if match is None:
            header = " | ".join(rules.requires_table_header)
            errors.append(f"{name}: needs a table with header | {header} |")
        elif rules.min_table_rows is not None and len(match.rows) < rules.min_table_rows:
            errors.append(f"{name}: table needs at least {rules.min_table_rows} rows")
    if rules.table_first_column_includes:
        firsts = {row[0] for table in tables for row in table.rows if row}
        missing = [value for value in rules.table_first_column_includes if value not in firsts]
        if missing:
            errors.append(f"{name}: table must include rows for {', '.join(missing)}")

    if rules.phase_pattern is not None:
        phase_re = re.compile(rules.phase_pattern)
        starts = [i for i, line in enumerate(content) if phase_re.match(line.strip())]
        if rules.exact_phases is not None and len(starts) != rules.exact_phases:
            errors.append(f"{name}: {len(starts)} phases, needs exactly {rules.exact_phases}")
        for position, start in enumerate(starts):
            end = starts[position + 1] if position + 1 < len(starts) else len(content)
            chunk = "\n".join(content[start:end])
            for required in rules.each_phase_requires:
                if required not in chunk:
                    title = _snippet(content[start], 20)
                    errors.append(f"{name}: '{title}' is missing '{required}'")

    for line_rule in rules.min_lines_matching:
        pattern = re.compile(line_rule.pattern)
        hits = [line for line in content if pattern.search(line.strip())]
        if len(hits) < line_rule.count:
            errors.append(f"{name}: needs at least {line_rule.count} {line_rule.label}")
        if rules.max_timestamp_seconds is not None:
            for line in hits:
                for minutes, seconds in _TIMESTAMP.findall(line):
                    total = int(minutes) * 60 + int(seconds)
                    if total > rules.max_timestamp_seconds:
                        errors.append(
                            f"{name}: timestamp {minutes}:{seconds} is past "
                            f"{rules.max_timestamp_seconds} seconds"
                        )

    if rules.none_text is not None:
        stripped = body.strip()
        if stripped.lower().startswith("- none") and stripped != rules.none_text:
            errors.append(f"{name}: a 'None' section must be exactly '{rules.none_text}'")
    return errors, warnings


# ---------------------------------------------------------------------------
# Fluff and placeholders
# ---------------------------------------------------------------------------


def _starts_with_phrase(line: str, phrases: list[str]) -> str | None:
    cleaned = line.strip().lstrip("-*0123456789. ").lower()
    for phrase in phrases:
        if cleaned.startswith(phrase) and (
            len(cleaned) == len(phrase) or not cleaned[len(phrase)].isalnum()
        ):
            return phrase
    return None


def check_fluff(sections: list[Section], phrases: list[str]) -> list[str]:
    errors: list[str] = []
    for section in sections:
        prose, _, _ = split_code(section.body)
        lines = [line for line in prose if line.strip()]
        if not lines:
            continue
        for label, line in (("start", lines[0]), ("end", lines[-1])):
            phrase = _starts_with_phrase(line, phrases)
            if phrase:
                errors.append(f"filler phrase '{phrase}' at the {label} of <{section.name}>")
    return errors


def check_placeholders(
    sections: list[Section], patterns: list[str], exempt: list[str], negation: str
) -> list[str]:
    compiled = [re.compile(pattern) for pattern in patterns]
    negation_re = re.compile(negation)
    errors: list[str] = []
    for section in sections:
        if section.name in exempt:
            continue
        in_code = False
        for offset, line in enumerate(section.body.splitlines()):
            if _FENCE.match(line):
                in_code = not in_code
                continue
            if not any(p.search(line) for p in compiled):
                continue
            # Prose such as "No TODO comments remain" names a placeholder to forbid it.
            # Inside code a placeholder is always a placeholder.
            if not in_code and negation_re.search(line):
                continue
            line_no = section.line + offset
            errors.append(f"placeholder in <{section.name}> line {line_no}: '{_snippet(line)}'")
    return errors


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def validate_output(
    output: str,
    archetype: str,
    *,
    special_case: str | None = None,
    schema: ArchetypeSchema | None = None,
    token_counter: TokenCounter | None = None,
    token_method: str | None = None,
) -> ValidationResult:
    """Validate one output. ``token_counter`` should be the base model's tokenizer once chosen."""
    schema = schema or load_schema()
    counter = token_counter or chars_div4
    method = token_method or ("chars/4" if token_counter is None else "tokenizer")
    if special_case is not None and special_case not in SPECIAL_CASES:
        raise ValueError(f"special_case must be one of {SPECIAL_CASES} or None")
    spec = schema.get(archetype)
    token_count = counter(output)
    errors: list[str] = []
    warnings: list[str] = []

    def result(found: list[str]) -> ValidationResult:
        return ValidationResult(
            ok=not errors,
            errors=errors,
            warnings=warnings,
            sections_found=found,
            token_count=token_count,
            token_method=method,
        )

    if not output.strip():
        errors.append("output is empty")
        return result([])

    first = output.lstrip()
    if not first.startswith("<"):
        phrase = _starts_with_phrase(first.splitlines()[0], schema.checks.fluff_phrases)
        if phrase:
            errors.append(f"filler phrase '{phrase}' at the start of the output")

    sections, structure_errors = parse_sections(output, schema.known_sections())
    errors.extend(structure_errors)
    found = [section.name for section in sections]

    if NOTICE_SECTION in found:
        if found != [NOTICE_SECTION]:
            errors.append("a <notice> must be the only section")
        elif special_case not in NOTICE_CASES:
            errors.append(
                "<notice> is only allowed for out_of_scope or harmful briefs "
                f"(this record is {special_case or 'a normal brief'})"
            )
        else:
            expected = schema.notice.messages[special_case]
            if sections[0].body.strip() != expected:
                errors.append(f"<notice> text must be exactly: {expected}")
        return result(found)

    if special_case in NOTICE_CASES:
        errors.append(f"a {special_case} brief must produce only the <notice> section")
        return result(found)

    errors.extend(check_order(found, spec.sections, archetype))
    for section in sections:
        rules = spec.rules.get(section.name)
        if rules is not None:
            section_errors, section_warnings = check_section_rules(
                section.name, section.body, rules
            )
            errors.extend(section_errors)
            warnings.extend(section_warnings)
    errors.extend(check_fluff(sections, schema.checks.fluff_phrases))
    errors.extend(
        check_placeholders(
            sections,
            schema.checks.placeholder_patterns,
            schema.checks.placeholder_exempt_sections,
            schema.checks.negation_pattern,
        )
    )
    if not schema.length.min_tokens <= token_count <= schema.length.max_tokens:
        errors.append(
            f"length {token_count} tokens ({method}) is outside "
            f"{schema.length.min_tokens}-{schema.length.max_tokens}"
        )
    return result(found)
