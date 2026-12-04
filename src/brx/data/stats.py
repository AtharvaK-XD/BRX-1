"""Counts for ``brx data stats`` (spec 10 and 11.8): taxonomy coverage, minimum-count gaps,
special cases, rejection reasons and the critique score distribution."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from brx import paths
from brx.config import DataConfig
from brx.data.generate import CritiqueEntry, read_rejections
from brx.data.taxonomy import Coverage, coverage
from brx.records import Record, read_jsonl


@dataclass
class DataStats:
    records: int
    coverage: Coverage
    special_cases: Counter[str]
    rejections: Counter[str]
    critique_overall: Counter[str]
    gaps: list[str] = field(default_factory=list)

    def tables(self) -> dict[str, dict[str, int]]:
        cov = self.coverage
        with_taxonomy = cov.total
        return {
            "Archetype": dict(sorted(cov.archetype.items())),
            "Complexity": dict(sorted(cov.complexity.items())),
            "Archetype x complexity": cov.pairs,
            "Domain": dict(sorted(cov.domain.items())),
            "Brief style": dict(sorted(cov.style.items())),
            "Persona": dict(sorted(cov.persona.items())),
            "ANSWERS block / stack named": {
                "with ANSWERS": cov.has_answers,
                "without ANSWERS": with_taxonomy - cov.has_answers,
                "stack named": cov.stack_hint,
                "stack not named": with_taxonomy - cov.stack_hint,
            },
            "Special cases": {
                "normal": self.records - sum(self.special_cases.values()),
                **dict(sorted(self.special_cases.items())),
            },
            "Rejections (all stages)": dict(sorted(self.rejections.items())),
            "Critique overall score (all attempts)": dict(sorted(self.critique_overall.items())),
        }


def collect_stats(
    records_file: Path,
    cfg: DataConfig,
    *,
    rejected_file: Path = paths.REJECTED,
    critiques_file: Path = paths.CRITIQUES,
) -> DataStats:
    records = read_jsonl(records_file, Record)
    normal = [(r.archetype, r.taxonomy) for r in records if r.taxonomy and r.special_case is None]
    cov = coverage(normal, cfg.taxonomy)
    rejections = Counter(r.reason for r in read_rejections(rejected_file))
    overall: Counter[str] = Counter()
    if critiques_file.is_file():
        for entry in read_jsonl(critiques_file, CritiqueEntry):
            overall[str(entry.scores.overall) if entry.scores else "parse failed"] += 1
    return DataStats(
        records=len(records),
        coverage=cov,
        special_cases=Counter(r.special_case for r in records if r.special_case),
        rejections=rejections,
        critique_overall=overall,
        gaps=cov.gaps,
    )
