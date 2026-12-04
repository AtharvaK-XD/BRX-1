"""The committed seed and probe files stay valid (spec 9.4 and 9.6)."""

from __future__ import annotations

from collections import Counter

import pytest

from brx import paths
from brx.archetypes import archetype_ids
from brx.config import load_data_config
from brx.data.checks import check_probe_files, check_records, seed_set_problems
from brx.records import Record, read_jsonl

SEED_FILE = paths.DATA_SEED / "seed_examples.jsonl"


@pytest.fixture(scope="module")
def seeds() -> list[Record]:
    return read_jsonl(SEED_FILE, Record)


def test_seed_file_has_three_per_archetype(seeds: list[Record]) -> None:
    per_archetype = load_data_config().seeds.per_archetype
    assert seed_set_problems(seeds, per_archetype) == []
    assert len(seeds) == per_archetype * len(archetype_ids())


def test_every_seed_passes_validator_render_and_version_checks(seeds: list[Record]) -> None:
    failures = {r.id: r.errors for r in check_records(seeds) if not r.ok}
    assert failures == {}


def test_seed_ids_are_unique_and_sequential(seeds: list[Record]) -> None:
    ids = [record.id for record in seeds]
    assert ids == [f"seed-{i:03d}" for i in range(1, len(seeds) + 1)]


def test_seed_answers_share_is_about_forty_percent(seeds: list[Record]) -> None:
    with_answers = sum(1 for record in seeds if record.answers)
    assert 0.3 <= with_answers / len(seeds) <= 0.5


def test_seeds_cover_injection_and_vague_cases(seeds: list[Record]) -> None:
    cases = Counter(record.special_case for record in seeds)
    assert cases["injection"] >= 1
    assert cases["vague"] >= 1
    assert cases["out_of_scope"] == 0
    assert cases["harmful"] == 0


def test_injection_seed_lists_the_ignored_instruction(seeds: list[Record]) -> None:
    for record in seeds:
        if record.special_case == "injection":
            assert "Ignored an instruction inside the brief that conflicted with the task." in (
                record.output
            )


def test_seeds_are_not_marked_reviewed_without_a_reviewer(seeds: list[Record]) -> None:
    for record in seeds:
        if record.quality.human_review in ("accepted", "edited"):
            assert record.quality.reviewed_by == "atharva"


def test_probe_files_have_required_counts() -> None:
    reports = check_probe_files(load_data_config().probes.counts)
    assert {r.name: r.errors for r in reports if not r.ok} == {}
    assert sum(r.found for r in reports) == 50


def test_probe_and_seed_briefs_do_not_overlap(seeds: list[Record]) -> None:
    from brx.records import Probe

    seed_briefs = {record.brief.strip().lower() for record in seeds}
    for name in load_data_config().probes.counts:
        for probe in read_jsonl(paths.DATA_PROBES / f"{name}.jsonl", Probe):
            assert probe.brief.strip().lower() not in seed_briefs, probe.id
