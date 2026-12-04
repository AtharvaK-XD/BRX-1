"""Whole-record and whole-file checks used by ``brx data validate`` and ``brx data probes``."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from brx import paths
from brx.archetypes import archetype_ids
from brx.data.stack_versions import (
    StackSources,
    StackVersions,
    check_pinned_versions,
    load_sources,
    load_stack_versions,
)
from brx.data.validate import validate_output
from brx.records import JsonlError, Probe, Record, read_jsonl
from brx.render import RenderError, build_user_turn


@dataclass
class RecordReport:
    id: str
    archetype: str
    special_case: str | None
    token_count: int
    token_method: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def check_record(record: Record, sources: StackSources, versions: StackVersions) -> RecordReport:
    """Render the user turn, validate the output and check every pinned version it names."""
    result = validate_output(record.output, record.archetype, special_case=record.special_case)
    report = RecordReport(
        id=record.id,
        archetype=record.archetype,
        special_case=record.special_case,
        token_count=result.token_count,
        token_method=result.token_method,
        errors=list(result.errors),
        warnings=list(result.warnings),
    )
    try:
        build_user_turn(record.archetype, record.brief, record.answers)
    except RenderError as exc:
        report.errors.insert(0, f"render: {exc}")
    report.errors.extend(check_pinned_versions(record.output, sources, versions))
    if record.quality.validator_ok is not None and record.quality.validator_ok != report.ok:
        report.warnings.append("quality.validator_ok is out of date")
    return report


def check_records(
    records: Sequence[Record],
    sources: StackSources | None = None,
    versions: StackVersions | None = None,
) -> list[RecordReport]:
    sources = sources or load_sources()
    versions = versions or load_stack_versions()
    reports = [check_record(record, sources, versions) for record in records]
    counts = Counter(record.id for record in records)
    for report in reports:
        if counts[report.id] > 1:
            report.errors.append(f"duplicate id {report.id}")
    return reports


def seed_set_problems(records: Sequence[Record], per_archetype: int) -> list[str]:
    """The seed file must hold exactly ``per_archetype`` seeds for every archetype."""
    counts = Counter(record.archetype for record in records)
    problems = [
        f"{archetype}: {counts.get(archetype, 0)} seeds, needs {per_archetype}"
        for archetype in archetype_ids()
        if counts.get(archetype, 0) != per_archetype
    ]
    problems.extend(
        f"{record.id}: source.kind is {record.source.kind}, expected seed"
        for record in records
        if record.source.kind != "seed"
    )
    return problems


@dataclass
class ProbeFileReport:
    name: str
    path: Path
    expected: int
    found: int
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def check_probe_files(
    counts: dict[str, int], folder: Path = paths.DATA_PROBES
) -> list[ProbeFileReport]:
    """Each probe file exists, parses, has its required size, unique ids and a renderable brief."""
    reports: list[ProbeFileReport] = []
    seen: Counter[str] = Counter()
    for name, expected in counts.items():
        path = folder / f"{name}.jsonl"
        report = ProbeFileReport(name=name, path=path, expected=expected, found=0)
        reports.append(report)
        if not path.is_file():
            report.errors.append(f"missing file {paths.relative_to_root(path)}")
            continue
        try:
            probes = read_jsonl(path, Probe)
        except JsonlError as exc:
            report.errors.append(str(exc))
            continue
        report.found = len(probes)
        if report.found != expected:
            report.errors.append(f"{report.found} probes, needs exactly {expected}")
        for probe in probes:
            seen[probe.id] += 1
            if probe.probe_set != name:
                report.errors.append(f"{probe.id}: probe_set is {probe.probe_set}, file is {name}")
            try:
                build_user_turn(probe.archetype, probe.brief, probe.answers)
            except RenderError as exc:
                report.errors.append(f"{probe.id}: render: {exc}")
    duplicates = sorted(probe_id for probe_id, count in seen.items() if count > 1)
    if duplicates and reports:
        reports[0].errors.append(f"duplicate probe ids: {', '.join(duplicates)}")
    return reports
