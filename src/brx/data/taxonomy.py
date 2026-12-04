"""Taxonomy cells for synthetic data (spec 10).

Every generated example is drawn from a cell: archetype, domain, complexity, brief style,
persona, whether it has an ANSWERS block and whether the brief names a stack. Weights come from
``configs/data.yaml``; the words each value turns into come from
``prompts/teacher_tables_v1.yaml``. Sampling is seeded, and the minimum counts per
archetype x complexity pair and per domain are enforced when the plan is big enough.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from brx import paths
from brx.archetypes import archetype_ids
from brx.config import TaxonomySection, load_config
from brx.records import Complexity, Taxonomy

TABLES_FILE: Path = paths.PROMPTS / "teacher_tables_v1.yaml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StyleText(_Strict):
    instruction: str = Field(min_length=1)
    min_words: int = Field(ge=1)
    max_words: int = Field(ge=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.min_words > self.max_words:
            raise ValueError("min_words is larger than max_words")
        return self


class StackHintText(_Strict):
    named: str = Field(min_length=1)
    not_named: str = Field(min_length=1)


class TeacherTables(_Strict):
    version: int
    archetype_human: dict[str, str]
    complexity_human: dict[str, str]
    styles: dict[str, StyleText]
    stack_hint: StackHintText
    section_guidance_common: dict[str, str] = {}
    section_guidance: dict[str, dict[str, str]] = {}
    brief_reject_prefixes: list[str] = []
    brief_banned_words: list[str] = []
    answer_topics: list[str] = Field(min_length=4)


@lru_cache(maxsize=2)
def load_tables(path: Path = TABLES_FILE) -> TeacherTables:
    return load_config(path, TeacherTables)


class Cell(_Strict):
    """One taxonomy cell: everything the brief generator needs to know about an example."""

    archetype: str
    domain: str
    complexity: Complexity
    style: str
    persona: str
    has_answers: bool
    stack_hint: bool

    def taxonomy(self) -> Taxonomy:
        return Taxonomy(
            domain=self.domain,
            complexity=self.complexity,
            style=self.style,
            persona=self.persona,
            has_answers=self.has_answers,
            stack_hint=self.stack_hint,
        )


def table_problems(tax: TaxonomySection, tables: TeacherTables) -> list[str]:
    """Every value the config can sample must have wording in the tables file."""
    problems: list[str] = []
    known = set(archetype_ids())
    for archetype in tax.archetype:
        if archetype not in known:
            problems.append(f"taxonomy.archetype has unknown archetype {archetype!r}")
        if archetype not in tables.archetype_human:
            problems.append(f"no archetype_human text for {archetype!r}")
    for complexity in tax.complexity:
        if complexity not in ("tiny", "small", "medium", "large"):
            problems.append(f"taxonomy.complexity has unknown value {complexity!r}")
        if complexity not in tables.complexity_human:
            problems.append(f"no complexity_human text for {complexity!r}")
    problems.extend(
        f"no style text for {style!r}" for style in tax.style if style not in tables.styles
    )
    return problems


def _pick(rng: random.Random, weights: dict[str, float]) -> str:
    names = list(weights)
    return rng.choices(names, weights=[weights[name] for name in names], k=1)[0]


def sample_cell(rng: random.Random, tax: TaxonomySection) -> Cell:
    """Draw one cell. The draw order is fixed, so a seed always gives the same cells."""
    return Cell(
        archetype=_pick(rng, tax.archetype),
        domain=rng.choice(tax.domains),
        complexity=_pick(rng, tax.complexity),
        style=_pick(rng, tax.style),
        persona=_pick(rng, tax.persona),
        has_answers=rng.random() < tax.answers_percent / 100,
        stack_hint=rng.random() < tax.stack_hint_percent / 100,
    )


def _pairs(tax: TaxonomySection) -> list[tuple[str, str]]:
    return [
        (archetype, complexity)
        for archetype, a_weight in tax.archetype.items()
        if a_weight > 0
        for complexity, c_weight in tax.complexity.items()
        if c_weight > 0
    ]


def minimums_feasible(n: int, tax: TaxonomySection) -> bool:
    """Whether a plan of ``n`` cells can hold every minimum count at once."""
    pairs_need = len(_pairs(tax)) * tax.min_per_archetype_complexity
    domains_need = len(tax.domains) * tax.min_per_domain
    return n >= pairs_need and n >= domains_need


def _expected_pair(tax: TaxonomySection, n: int, pair: tuple[str, str]) -> float:
    a_total = sum(tax.archetype.values())
    c_total = sum(tax.complexity.values())
    return n * tax.archetype[pair[0]] / a_total * tax.complexity[pair[1]] / c_total


def _enforce_pair_minimum(cells: list[Cell], rng: random.Random, tax: TaxonomySection) -> None:
    minimum = tax.min_per_archetype_complexity
    pairs = _pairs(tax)
    counts = Counter((cell.archetype, cell.complexity) for cell in cells)
    for pair in pairs:
        while counts[pair] < minimum:
            donors = [p for p in pairs if counts[p] > minimum]
            donor = max(donors, key=lambda p: (counts[p] - _expected_pair(tax, len(cells), p), p))
            index = rng.choice(
                [i for i, cell in enumerate(cells) if (cell.archetype, cell.complexity) == donor]
            )
            cells[index] = cells[index].model_copy(
                update={"archetype": pair[0], "complexity": pair[1]}
            )
            counts[donor] -= 1
            counts[pair] += 1


def _enforce_domain_minimum(cells: list[Cell], rng: random.Random, tax: TaxonomySection) -> None:
    minimum = tax.min_per_domain
    counts = Counter(cell.domain for cell in cells)
    for domain in tax.domains:
        while counts[domain] < minimum:
            donor = max(
                (d for d in tax.domains if counts[d] > minimum), key=lambda d: (counts[d], d)
            )
            index = rng.choice([i for i, cell in enumerate(cells) if cell.domain == donor])
            cells[index] = cells[index].model_copy(update={"domain": domain})
            counts[donor] -= 1
            counts[domain] += 1


def plan_cells(n: int, tax: TaxonomySection, seed: int) -> list[Cell]:
    """The full, deterministic list of cells for ``n`` examples (minimums enforced if feasible)."""
    if n < 1:
        raise ValueError("n must be at least 1")
    rng = random.Random(seed)
    cells = [sample_cell(rng, tax) for _ in range(n)]
    if minimums_feasible(n, tax):
        _enforce_pair_minimum(cells, rng, tax)
        _enforce_domain_minimum(cells, rng, tax)
    return cells


def planned_id(index: int) -> str:
    """Id of the cell at ``index`` (0-based) in the plan."""
    return f"syn-{index + 1:06d}"


def brief_prompt_values(cell: Cell, tables: TeacherTables) -> dict[str, str]:
    """Values for ``prompts/teacher_brief_v1.txt``."""
    style = tables.styles[cell.style]
    hint = tables.stack_hint.named if cell.stack_hint else tables.stack_hint.not_named
    return {
        "persona": cell.persona,
        "complexity": tables.complexity_human[cell.complexity],
        "archetype_human": tables.archetype_human[cell.archetype],
        "domain": cell.domain,
        "style_instructions": style.instruction,
        "stack_hint_instruction": hint,
        "min_words": str(style.min_words),
        "max_words": str(style.max_words),
    }


class Coverage(BaseModel):
    """Counts per axis for a set of records, and the cells below their minimum."""

    total: int
    archetype: dict[str, int]
    complexity: dict[str, int]
    style: dict[str, int]
    persona: dict[str, int]
    domain: dict[str, int]
    has_answers: int
    stack_hint: int
    pairs: dict[str, int]
    gaps: list[str]


def coverage(items: Iterable[tuple[str, Taxonomy]], tax: TaxonomySection) -> Coverage:
    """Count (archetype, taxonomy) items per axis and list every minimum that is not met."""
    rows = list(items)
    pairs = Counter((archetype, t.complexity) for archetype, t in rows)
    domains = Counter(t.domain for _, t in rows)
    gaps = [
        f"{a} x {c}: {pairs[(a, c)]} (minimum {tax.min_per_archetype_complexity})"
        for a, c in _pairs(tax)
        if pairs[(a, c)] < tax.min_per_archetype_complexity
    ]
    gaps.extend(
        f"domain {d}: {domains[d]} (minimum {tax.min_per_domain})"
        for d in tax.domains
        if domains[d] < tax.min_per_domain
    )
    return Coverage(
        total=len(rows),
        archetype=dict(Counter(a for a, _ in rows)),
        complexity=dict(Counter(t.complexity for _, t in rows)),
        style=dict(Counter(t.style for _, t in rows)),
        persona=dict(Counter(t.persona for _, t in rows)),
        domain=dict(domains),
        has_answers=sum(1 for _, t in rows if t.has_answers),
        stack_hint=sum(1 for _, t in rows if t.stack_hint),
        pairs={f"{a} x {c}": count for (a, c), count in sorted(pairs.items())},
        gaps=gaps,
    )
