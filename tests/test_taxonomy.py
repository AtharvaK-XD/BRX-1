from collections import Counter

import pytest

from brx.config import load_data_config
from brx.data.prompts import PROMPT_BRIEF, fill, load_prompt
from brx.data.taxonomy import (
    brief_prompt_values,
    coverage,
    load_tables,
    minimums_feasible,
    plan_cells,
    planned_id,
    table_problems,
)


@pytest.fixture(scope="module")
def full_plan():
    cfg = load_data_config()
    return cfg, plan_cells(cfg.generation.plan_size, cfg.taxonomy, cfg.seed)


def test_committed_tables_cover_every_config_value() -> None:
    assert table_problems(load_data_config().taxonomy, load_tables()) == []


def test_plan_is_deterministic() -> None:
    tax = load_data_config().taxonomy
    assert plan_cells(200, tax, 1) == plan_cells(200, tax, 1)
    assert plan_cells(200, tax, 1) != plan_cells(200, tax, 2)


def test_full_plan_meets_every_minimum(full_plan) -> None:
    cfg, cells = full_plan
    assert minimums_feasible(len(cells), cfg.taxonomy)
    report = coverage(((c.archetype, c.taxonomy()) for c in cells), cfg.taxonomy)
    assert report.gaps == []
    assert report.total == 1800


def test_full_plan_follows_the_weights(full_plan) -> None:
    cfg, cells = full_plan
    n = len(cells)
    archetypes = Counter(c.archetype for c in cells)
    total = sum(cfg.taxonomy.archetype.values())
    for name, weight in cfg.taxonomy.archetype.items():
        assert abs(archetypes[name] / n - weight / total) < 0.04, name
    answers = sum(c.has_answers for c in cells) / n
    hints = sum(c.stack_hint for c in cells) / n
    assert abs(answers - 0.40) < 0.04
    assert abs(hints - 0.35) < 0.04


def test_small_plan_skips_minimums_without_error() -> None:
    tax = load_data_config().taxonomy
    cells = plan_cells(50, tax, 3407)
    assert len(cells) == 50
    assert not minimums_feasible(50, tax)
    assert coverage(((c.archetype, c.taxonomy()) for c in cells), tax).gaps


def test_plan_rejects_zero() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        plan_cells(0, load_data_config().taxonomy, 1)


def test_planned_ids_are_record_ids() -> None:
    assert planned_id(0) == "syn-000001"
    assert planned_id(1799) == "syn-001800"


def test_brief_prompt_fills_every_placeholder(full_plan) -> None:
    _, cells = full_plan
    tables = load_tables()
    for cell in cells[:40]:
        text = fill(load_prompt(PROMPT_BRIEF), brief_prompt_values(cell, tables))
        assert "{{" not in text
        assert cell.domain in text


def test_taxonomy_record_matches_cell(full_plan) -> None:
    _, cells = full_plan
    cell = cells[0]
    tax = cell.taxonomy()
    assert (tax.domain, tax.complexity, tax.has_answers) == (
        cell.domain,
        cell.complexity,
        cell.has_answers,
    )
