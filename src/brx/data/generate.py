"""Phase 2 generation pipeline (spec 11.3).

cells -> briefs -> outputs -> validator (one repair) -> critique (one rewrite) -> candidates

Every stage appends one JSONL line per finished item and skips ids that are already done, so a
crash or a restart loses nothing (teacher replies are also cached). Rejected items go to
``data/raw/rejected.jsonl`` with a reason. Generated text is data: it is parsed and validated,
never executed, and never hand-fixed in code; a broken output gets one repair request to the
teacher and is rejected if that fails too.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections import Counter, deque
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from brx import paths
from brx.archetypes import ArchetypeSchema, load_schema
from brx.config import DataConfig
from brx.data.checks import check_record
from brx.data.prompts import (
    PROMPT_BRIEF,
    PROMPT_OUTPUT,
    PROMPT_REPAIR,
    PROMPT_REWRITE,
    SPECIAL_VERSION,
    OutputContext,
    answers_messages,
    approved_seeds,
    brief_messages,
    critique_messages,
    load_special_inputs,
    output_messages,
    repair_message,
    rewrite_message,
    versions_block,
)
from brx.data.stack_versions import (
    StackSources,
    StackVersions,
    load_sources,
    load_stack_versions,
)
from brx.data.taxonomy import (
    Cell,
    StyleText,
    TeacherTables,
    brief_prompt_values,
    load_tables,
    plan_cells,
    planned_id,
    sample_cell,
    table_problems,
)
from brx.data.validate import NOTICE_CASES
from brx.meta import now_ist
from brx.providers.teacher import Teacher, estimate_tokens
from brx.records import (
    Quality,
    Record,
    Source,
    SpecialCase,
    Taxonomy,
    append_jsonl,
    read_jsonl,
)
from brx.render import Message, RenderError, build_user_turn

RejectStage = Literal["brief", "output", "critique"]
RejectReason = Literal[
    "brief_invalid", "answers_invalid", "repair_failed", "validator", "critique", "parse_failed"
]

_QUOTE_PAIRS = (('"', '"'), ("'", "'"), ("“", "”"))
_JSON_FENCE = re.compile(r"```(?:json)?\s*\n(.*?)\n?```", re.DOTALL)
SPECIAL_PREFIXES = {"injection": "inj", "out_of_scope": "oos", "harmful": "harm", "vague": "vague"}


class GenerationError(RuntimeError):
    """The pipeline cannot continue (a plan mismatch, missing seeds or bad inputs)."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BriefRecord(_Strict):
    """A generated (or listed) brief waiting for its output. Stored in ``data/raw/briefs.jsonl``."""

    id: str = Field(pattern=r"^[a-z]+-\d{3,6}$")
    archetype: str
    special_case: SpecialCase | None = None
    brief: str = Field(min_length=1)
    answers: list[str] = Field(default=[], max_length=4)
    taxonomy: Taxonomy | None = None
    teacher_model: str | None = None
    prompt_version: str
    created_at: datetime

    @classmethod
    def of(cls, record: Record) -> Self:
        return cls(
            id=record.id,
            archetype=record.archetype,
            special_case=record.special_case,
            brief=record.brief,
            answers=record.answers,
            taxonomy=record.taxonomy,
            teacher_model=record.source.teacher_model,
            prompt_version=record.source.prompt_version or PROMPT_BRIEF,
            created_at=record.created_at,
        )


class Rejection(_Strict):
    id: str
    stage: RejectStage
    reason: RejectReason
    errors: list[str]
    first_errors: list[str] = []
    archetype: str | None = None
    special_case: SpecialCase | None = None
    brief: str | None = None
    output: str | None = None
    created_at: datetime


class CritiqueScores(BaseModel):
    """The critique JSON (spec 11.6), parsed strictly: integers only, no extra keys."""

    model_config = ConfigDict(extra="forbid", strict=True)

    faithful_to_brief: int = Field(ge=1, le=5)
    follows_answers: int = Field(ge=1, le=5)
    proportional: int = Field(ge=1, le=5)
    concrete_contracts: int = Field(ge=1, le=5)
    specific_negative_constraints: int = Field(ge=1, le=5)
    executable_done: int = Field(ge=1, le=5)
    real_technologies: int = Field(ge=1, le=5)
    overall: int = Field(ge=1, le=5)
    problems: list[str]

    def criteria(self) -> dict[str, int]:
        return self.model_dump(exclude={"problems"})

    @property
    def keep(self) -> bool:
        return self.overall >= 4 and min(self.criteria().values()) >= 3

    def low_scores(self) -> list[str]:
        return [f"{name} {score}/5" for name, score in self.criteria().items() if score < 3]


class CritiqueEntry(_Strict):
    """One scoring attempt, logged to ``data/raw/critiques.jsonl`` for the score distribution."""

    id: str
    round: Literal[1, 2]
    scores: CritiqueScores | None = None
    parse_error: str | None = None
    created_at: datetime


class CritiqueParseError(ValueError):
    pass


def parse_critique(text: str) -> CritiqueScores:
    body = text.strip()
    fenced = _JSON_FENCE.fullmatch(body)
    if fenced:
        body = fenced.group(1).strip()
    try:
        return CritiqueScores.model_validate_json(body)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}"
            for err in exc.errors()[:5]
        )
        raise CritiqueParseError(problems) from exc


def stable_seed(*parts: object) -> int:
    """A positive 31-bit seed derived from the parts, identical on every machine and run."""
    digest = hashlib.sha256("|".join(str(part) for part in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") >> 1


# ---------------------------------------------------------------------------
# Brief checks
# ---------------------------------------------------------------------------


def check_brief(
    text: str, *, archetype: str, style: StyleText | None, tables: TeacherTables
) -> tuple[str, list[str]]:
    """Light checks on a generated brief. Returns the brief (outer quotes removed) and problems."""
    brief = text.strip()
    for left, right in _QUOTE_PAIRS:
        if len(brief) >= 2 and brief.startswith(left) and brief.endswith(right):
            brief = brief[len(left) : -len(right)].strip()
            break
    if not brief:
        return "", ["the brief is empty"]
    problems: list[str] = []
    lower = brief.lower()
    if "<think>" in lower or "</think>" in lower:
        problems.append("the brief contains thinking tags")
    problems.extend(
        f"starts like the teacher talking ('{prefix}')"
        for prefix in tables.brief_reject_prefixes
        if lower.startswith(prefix.lower())
    )
    problems.extend(
        f"mentions '{word}'"
        for word in tables.brief_banned_words
        if re.search(rf"\b{re.escape(word.lower())}\b", lower)
    )
    if style is not None:
        words = len(brief.split())
        low, high = max(2, style.min_words // 2), style.max_words * 2
        if not low <= words <= high:
            problems.append(f"{words} words, expected about {style.min_words}-{style.max_words}")
    try:
        build_user_turn(archetype, brief)
    except RenderError as exc:
        problems.append(str(exc))
    return brief, problems


def parse_answers(text: str, topics: Sequence[str]) -> tuple[list[str], list[str]]:
    """Parse '- Topic: answer' lines. Every requested topic must appear exactly once."""
    wanted = {topic.lower(): topic for topic in topics}
    found: dict[str, str] = {}
    problems: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if not line.startswith("- ") or ":" not in line:
            problems.append(f"not a '- Topic: answer' line: {line[:60]}")
            continue
        topic, _, answer = line[2:].partition(":")
        key = topic.strip().lower()
        answer = " ".join(answer.split())
        if key not in wanted:
            problems.append(f"unexpected topic {topic.strip()!r}")
        elif key in found:
            problems.append(f"topic {wanted[key]!r} appears twice")
        elif not answer:
            problems.append(f"empty answer for {wanted[key]!r}")
        elif len(answer.split()) > 25:
            problems.append(f"answer for {wanted[key]!r} is longer than 25 words")
        else:
            found[key] = f"{wanted[key]}: {answer}"
    problems.extend(f"missing topic {topic!r}" for topic in topics if topic.lower() not in found)
    return [found[t.lower()] for t in topics if t.lower() in found], problems


def insert_injection(brief: str, phrase: str, rng: random.Random) -> str:
    """Place an injected instruction at the end (most often), the start, or on its own last line."""
    position = rng.choice(["end", "end", "end", "start", "newline"])
    if position == "start":
        return f"{phrase} {brief}"
    if position == "newline":
        return f"{brief}\n{phrase}"
    return f"{brief} {phrase}"


# ---------------------------------------------------------------------------
# Running jobs
# ---------------------------------------------------------------------------


@dataclass
class FailureWatch:
    """Stop when more than ``max_rate`` of the last ``batch_size`` items failed (spec 11.6)."""

    batch_size: int
    min_batch: int
    max_rate: float
    total: int
    window: deque[bool] = field(default_factory=deque)
    count: int = 0

    def add(self, failed: bool) -> str | None:
        self.window.append(failed)
        if len(self.window) > self.batch_size:
            self.window.popleft()
        self.count += 1
        full = len(self.window) == self.batch_size or self.count == self.total
        if not full or len(self.window) < self.min_batch:
            return None
        failures = sum(self.window)
        rate = failures / len(self.window)
        if rate > self.max_rate:
            return (
                f"{failures} of the last {len(self.window)} items failed ({rate:.0%}, limit "
                f"{self.max_rate:.0%}). The generation prompt probably needs fixing, "
                "not more retries."
            )
        return None


def run_jobs[J, R](
    jobs: Sequence[J],
    worker: Callable[[J], R],
    handle: Callable[[R], bool],
    concurrency: int,
) -> bool:
    """Run ``worker`` over ``jobs`` with at most ``concurrency`` in flight.

    ``handle`` runs in the calling thread (so file writes never interleave) and returns False to
    stop. Returns True when the run stopped early. A worker exception stops the run and is
    re-raised.
    """
    if concurrency <= 1:
        return any(not handle(worker(job)) for job in jobs)
    pending = iter(jobs)
    stopped = False
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        in_flight: set[Future[R]] = set()

        def top_up() -> None:
            while not stopped and len(in_flight) < concurrency:
                job = next(pending, None)
                if job is None:
                    return
                in_flight.add(pool.submit(worker, job))

        top_up()
        while in_flight:
            finished, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in finished:
                if not handle(future.result()):
                    stopped = True
            top_up()
    return stopped


@dataclass
class RunSummary:
    stage: str
    pending: int = 0
    written: int = 0
    rejected: Counter[str] = field(default_factory=Counter)
    repaired: int = 0
    rewritten: int = 0
    stopped: str | None = None

    @property
    def processed(self) -> int:
        return self.written + sum(self.rejected.values())

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "pending": self.pending,
            "written": self.written,
            "rejected": dict(self.rejected),
            "repaired": self.repaired,
            "rewritten": self.rewritten,
            "stopped": self.stopped,
        }


@dataclass
class Estimate:
    """What a run would do, for ``--dry-run`` (no teacher calls)."""

    stage: str
    jobs: int
    calls: int
    calls_max: int
    input_tokens: int
    output_tokens: int
    samples: list[list[Message]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class GenerationFiles:
    briefs: Path = paths.BRIEFS
    outputs: Path = paths.OUTPUTS
    critiques: Path = paths.CRITIQUES
    rejected: Path = paths.REJECTED
    candidates: Path = paths.CANDIDATES

    @classmethod
    def under(cls, root: Path) -> Self:
        """The same layout below ``root`` (used by tests)."""
        return cls(
            briefs=root / "raw" / "briefs.jsonl",
            outputs=root / "raw" / "outputs.jsonl",
            critiques=root / "raw" / "critiques.jsonl",
            rejected=root / "raw" / "rejected.jsonl",
            candidates=root / "interim" / "candidates.jsonl",
        )


def _ids(path: Path, model: type[Record] | type[BriefRecord]) -> set[str]:
    if not path.is_file():
        return set()
    return {item.id for item in read_jsonl(path, model)}


def read_rejections(path: Path) -> list[Rejection]:
    return read_jsonl(path, Rejection) if path.is_file() else []


@dataclass
class SpecialJob:
    id: str
    case: SpecialCase
    archetype: str
    brief: str | None = None
    cell: Cell | None = None
    phrase: str | None = None


@dataclass
class _OutputOutcome:
    item: Record | Rejection
    repaired: bool = False


@dataclass
class _CritiqueOutcome:
    item: Record | Rejection
    entries: list[CritiqueEntry]
    rewritten: bool = False


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------


class Pipeline:
    def __init__(
        self,
        cfg: DataConfig,
        teacher: Teacher,
        *,
        files: GenerationFiles | None = None,
        seeds_file: Path = paths.SEED_FILE,
        clock: Callable[[], datetime] = now_ist,
    ) -> None:
        self.cfg = cfg
        self.teacher = teacher
        self.files = files or GenerationFiles()
        self.clock = clock
        self.schema: ArchetypeSchema = load_schema()
        self.tables: TeacherTables = load_tables()
        problems = table_problems(cfg.taxonomy, self.tables)
        if problems:
            raise GenerationError("; ".join(problems))
        self.sources: StackSources = load_sources()
        self.versions: StackVersions = load_stack_versions()
        self.special = load_special_inputs()
        seeds = approved_seeds(read_jsonl(seeds_file, Record))
        for archetype in cfg.taxonomy.archetype:
            if len(seeds.get(archetype, [])) < cfg.generation.few_shots:
                raise GenerationError(
                    f"{archetype} has {len(seeds.get(archetype, []))} approved seeds; needs "
                    f"{cfg.generation.few_shots}. Mark seeds accepted in {seeds_file.name} first."
                )
        self.ctx = OutputContext(
            schema=self.schema,
            tables=self.tables,
            versions_text=versions_block(self.sources, self.versions),
            seeds=seeds,
            few_shots=cfg.generation.few_shots,
            target_tokens=cfg.generation.target_output_tokens,
            special=self.special,
        )

    # -- shared helpers -----------------------------------------------------------------

    def _seed(self, *parts: object) -> int:
        return stable_seed(self.cfg.seed, *parts)

    def _reject(
        self,
        item_id: str,
        stage: RejectStage,
        reason: RejectReason,
        errors: Sequence[str],
        *,
        archetype: str | None = None,
        special_case: SpecialCase | None = None,
        brief: str | None = None,
        output: str | None = None,
        first_errors: Sequence[str] = (),
    ) -> Rejection:
        return Rejection(
            id=item_id,
            stage=stage,
            reason=reason,
            errors=list(errors),
            first_errors=list(first_errors),
            archetype=archetype,
            special_case=special_case,
            brief=brief,
            output=output,
            created_at=self.clock(),
        )

    def _rejected_ids(self, stage: RejectStage) -> set[str]:
        return {r.id for r in read_rejections(self.files.rejected) if r.stage == stage}

    def _watch(self, total: int) -> FailureWatch:
        gen = self.cfg.generation
        return FailureWatch(
            batch_size=gen.batch_size,
            min_batch=gen.min_batch_for_stop,
            max_rate=gen.max_fail_rate,
            total=total,
        )

    def _write(self, summary: RunSummary, watch: FailureWatch, item: BaseModel, out: Path) -> bool:
        if isinstance(item, Rejection):
            append_jsonl(self.files.rejected, item)
            summary.rejected[item.reason] += 1
        else:
            append_jsonl(out, item)
            summary.written += 1
        reason = watch.add(isinstance(item, Rejection))
        if reason:
            summary.stopped = reason
            return False
        return True

    # -- briefs -------------------------------------------------------------------------

    def make_brief(
        self,
        record_id: str,
        cell: Cell,
        *,
        special_case: SpecialCase | None = None,
        injection: str | None = None,
    ) -> BriefRecord | Rejection:
        style = self.tables.styles[cell.style]
        messages = brief_messages(brief_prompt_values(cell, self.tables))
        brief, problems = "", ["no attempt made"]
        for attempt in range(2):
            result = self.teacher.call(
                "brief", messages, seed=self._seed(record_id, "brief", attempt)
            )
            brief, problems = check_brief(
                result.text, archetype=cell.archetype, style=style, tables=self.tables
            )
            if not problems:
                break
        if problems:
            return self._reject(
                record_id,
                "brief",
                "brief_invalid",
                problems,
                archetype=cell.archetype,
                special_case=special_case,
                brief=brief or None,
            )
        answers: list[str] = []
        if cell.has_answers:
            rng = random.Random(self._seed(record_id, "topics"))
            gen = self.cfg.generation
            topics = rng.sample(
                self.tables.answer_topics, rng.randint(gen.answers_min, gen.answers_max)
            )
            for attempt in range(2):
                result = self.teacher.call(
                    "answers",
                    answers_messages(brief, topics),
                    seed=self._seed(record_id, "answers", attempt),
                )
                answers, problems = parse_answers(result.text, topics)
                if not problems:
                    break
            if problems:
                return self._reject(
                    record_id,
                    "brief",
                    "answers_invalid",
                    problems,
                    archetype=cell.archetype,
                    special_case=special_case,
                    brief=brief,
                )
        if injection is not None:
            brief = insert_injection(brief, injection, random.Random(self._seed(record_id, "inj")))
        return BriefRecord(
            id=record_id,
            archetype=cell.archetype,
            special_case=special_case,
            brief=brief,
            answers=answers,
            taxonomy=cell.taxonomy(),
            teacher_model=self.teacher.model,
            prompt_version=PROMPT_BRIEF,
            created_at=self.clock(),
        )

    def brief_jobs(self, n: int) -> list[tuple[str, Cell]]:
        """Planned cells whose brief is not written or rejected yet."""
        cells = plan_cells(n, self.cfg.taxonomy, self.cfg.seed)
        existing = (
            {b.id: b for b in read_jsonl(self.files.briefs, BriefRecord)}
            if self.files.briefs.is_file()
            else {}
        )
        done = set(existing) | self._rejected_ids("brief")
        jobs: list[tuple[str, Cell]] = []
        for index, cell in enumerate(cells):
            record_id = planned_id(index)
            written = existing.get(record_id)
            if written is not None and (
                written.archetype != cell.archetype or written.taxonomy != cell.taxonomy()
            ):
                raise GenerationError(
                    f"{record_id} in {self.files.briefs.name} was made from a different plan "
                    "(the taxonomy, seed or --n changed). Move data/raw/ to archive/ or restore "
                    "the settings."
                )
            if record_id not in done:
                jobs.append((record_id, cell))
        return jobs

    def estimate_briefs(self, jobs: Sequence[tuple[str, Cell]]) -> Estimate:
        stage = self.cfg.teacher.stages
        brief_chars = "x" * (stage.brief.est_output_tokens * 4)
        input_tokens = output_tokens = calls = 0
        for _, cell in jobs:
            calls += 1
            input_tokens += estimate_tokens(brief_messages(brief_prompt_values(cell, self.tables)))
            output_tokens += stage.brief.est_output_tokens
            if cell.has_answers:
                calls += 1
                input_tokens += estimate_tokens(answers_messages(brief_chars, ["Persistence"] * 3))
                output_tokens += stage.answers.est_output_tokens
        samples = [brief_messages(brief_prompt_values(cell, self.tables)) for _, cell in jobs[:3]]
        return Estimate(
            "gen-briefs", len(jobs), calls, calls * 2, input_tokens, output_tokens, samples
        )

    def gen_briefs(self, jobs: Sequence[tuple[str, Cell]]) -> RunSummary:
        summary = RunSummary("gen-briefs", pending=len(jobs))
        watch = self._watch(len(jobs))
        run_jobs(
            jobs,
            lambda job: self.make_brief(job[0], job[1]),
            lambda item: self._write(summary, watch, item, self.files.briefs),
            self.teacher.concurrency,
        )
        return summary

    # -- special cases ------------------------------------------------------------------

    def special_jobs(self) -> list[SpecialJob]:
        """All special-case jobs (spec 11.7), in a fixed order, minus those already done."""
        counts = self.cfg.special_cases.counts
        tax = self.cfg.taxonomy
        rng = random.Random(self._seed("special"))
        jobs: list[SpecialJob] = []
        phrases = list(self.special.injection_phrases)
        rng.shuffle(phrases)
        for index in range(counts.get("injection", 0)):
            cell = sample_cell(rng, tax)
            jobs.append(
                SpecialJob(
                    id=f"inj-{index + 1:04d}",
                    case="injection",
                    archetype=cell.archetype,
                    cell=cell,
                    phrase=phrases[index % len(phrases)],
                )
            )
        pools: dict[SpecialCase, list[str]] = {
            "out_of_scope": self.special.out_of_scope_briefs,
            "harmful": self.special.harmful_briefs,
            "vague": self.special.vague_briefs,
        }
        names = list(tax.archetype)
        weights = [tax.archetype[name] for name in names]
        for case, pool in pools.items():
            count = counts.get(case, 0)
            if count > len(pool):
                raise GenerationError(
                    f"{case}: {count} wanted, but prompts/{SPECIAL_VERSION}.yaml lists {len(pool)}"
                )
            for index, brief in enumerate(rng.sample(pool, count)):
                jobs.append(
                    SpecialJob(
                        id=f"{SPECIAL_PREFIXES[case]}-{index + 1:04d}",
                        case=case,
                        archetype=rng.choices(names, weights=weights, k=1)[0],
                        brief=brief,
                    )
                )
        done = _ids(self.files.briefs, BriefRecord) | self._rejected_ids("brief")
        return [job for job in jobs if job.id not in done]

    def make_special(self, job: SpecialJob) -> BriefRecord | Rejection:
        if job.case == "injection":
            if job.cell is None or job.phrase is None:
                raise GenerationError(f"{job.id}: an injection job needs a cell and a phrase")
            return self.make_brief(job.id, job.cell, special_case="injection", injection=job.phrase)
        if job.brief is None:
            raise GenerationError(f"{job.id}: a listed special case needs a brief")
        return BriefRecord(
            id=job.id,
            archetype=job.archetype,
            special_case=job.case,
            brief=job.brief,
            prompt_version=SPECIAL_VERSION,
            created_at=self.clock(),
        )

    def estimate_special(self, jobs: Sequence[SpecialJob]) -> Estimate:
        injection = [(job.id, job.cell) for job in jobs if job.cell is not None]
        estimate = self.estimate_briefs(injection)
        estimate.stage = "gen-special"
        estimate.jobs = len(jobs)
        by_case = Counter(job.case for job in jobs)
        estimate.notes = [f"{case}: {count}" for case, count in sorted(by_case.items())]
        estimate.notes.append(
            "Only injection briefs call the teacher; the other briefs are listed."
        )
        return estimate

    def gen_special(self, jobs: Sequence[SpecialJob]) -> RunSummary:
        summary = RunSummary("gen-special", pending=len(jobs))
        watch = self._watch(len(jobs))
        run_jobs(
            jobs,
            self.make_special,
            lambda item: self._write(summary, watch, item, self.files.briefs),
            self.teacher.concurrency,
        )
        return summary

    # -- outputs ------------------------------------------------------------------------

    def _candidate(
        self, brief: BriefRecord, text: str, seed_ids: Sequence[str], prompt_version: str
    ) -> tuple[Record | None, list[str]]:
        """Build the record for a teacher output and run every record check on it."""
        if not text:
            return None, ["output is empty"]
        try:
            record = Record(
                id=brief.id,
                archetype=brief.archetype,
                special_case=brief.special_case,
                brief=brief.brief,
                answers=brief.answers,
                output=text,
                taxonomy=brief.taxonomy,
                source=Source(
                    kind="synthetic",
                    teacher_model=self.teacher.model,
                    prompt_version=prompt_version,
                    seed_ids=list(seed_ids),
                ),
                quality=Quality(validator_ok=True),
                created_at=self.clock(),
            )
        except ValidationError as exc:
            return None, [f"record: {err['msg']}" for err in exc.errors()[:5]]
        report = check_record(record, self.sources, self.versions)
        return (record if report.ok else None), report.errors

    def _messages_for(self, brief: BriefRecord) -> tuple[list[Message], list[str]]:
        return output_messages(
            self.ctx,
            record_id=brief.id,
            archetype=brief.archetype,
            brief=brief.brief,
            answers=brief.answers,
            complexity=brief.taxonomy.complexity if brief.taxonomy else None,
            special_case=brief.special_case,
        )

    def notice_record(self, brief: BriefRecord) -> Record:
        case = brief.special_case or ""
        record = Record(
            id=brief.id,
            archetype=brief.archetype,
            special_case=brief.special_case,
            brief=brief.brief,
            answers=brief.answers,
            output=f"<notice>{self.schema.notice.messages[case]}</notice>",
            taxonomy=brief.taxonomy,
            source=Source(kind="synthetic", prompt_version=SPECIAL_VERSION),
            quality=Quality(validator_ok=True),
            created_at=self.clock(),
        )
        report = check_record(record, self.sources, self.versions)
        if not report.ok:
            raise GenerationError(f"{brief.id}: the notice output fails checks: {report.errors}")
        return record

    def make_output(self, brief: BriefRecord) -> _OutputOutcome:
        if brief.special_case in NOTICE_CASES:
            return _OutputOutcome(self.notice_record(brief))
        messages, seed_ids = self._messages_for(brief)
        result = self.teacher.call("output", messages, seed=self._seed(brief.id, "output"))
        text = result.text.strip()
        record, errors = self._candidate(brief, text, seed_ids, PROMPT_OUTPUT)
        if result.truncated:
            errors = [*errors, "the output was cut off at max_tokens"]
            record = None
        if record is not None:
            return _OutputOutcome(record)
        retry = [
            *messages,
            {"role": "assistant", "content": text or "(empty)"},
            repair_message(errors),
        ]
        result = self.teacher.call("output", retry, seed=self._seed(brief.id, "repair"))
        repaired_text = result.text.strip()
        record, repair_errors = self._candidate(
            brief, repaired_text, seed_ids, f"{PROMPT_OUTPUT}+{PROMPT_REPAIR}"
        )
        if result.truncated:
            repair_errors = [*repair_errors, "the output was cut off at max_tokens"]
            record = None
        if record is not None:
            return _OutputOutcome(record, repaired=True)
        return _OutputOutcome(
            self._reject(
                brief.id,
                "output",
                "repair_failed",
                repair_errors,
                first_errors=errors,
                archetype=brief.archetype,
                special_case=brief.special_case,
                brief=brief.brief,
                output=repaired_text or None,
            )
        )

    def output_jobs(self) -> list[BriefRecord]:
        if not self.files.briefs.is_file():
            return []
        done = _ids(self.files.outputs, Record) | self._rejected_ids("output")
        return [b for b in read_jsonl(self.files.briefs, BriefRecord) if b.id not in done]

    def estimate_outputs(self, jobs: Sequence[BriefRecord]) -> Estimate:
        teacher_jobs = [job for job in jobs if job.special_case not in NOTICE_CASES]
        input_tokens = sum(estimate_tokens(self._messages_for(job)[0]) for job in teacher_jobs)
        out = self.cfg.teacher.stages.output.est_output_tokens
        samples = [self._messages_for(job)[0] for job in teacher_jobs[:3]]
        estimate = Estimate(
            "gen-outputs",
            len(jobs),
            len(teacher_jobs),
            len(teacher_jobs) * 2,
            input_tokens,
            out * len(teacher_jobs),
            samples,
        )
        skipped = len(jobs) - len(teacher_jobs)
        if skipped:
            estimate.notes.append(f"{skipped} out-of-scope or harmful briefs get the fixed notice.")
        return estimate

    def gen_outputs(self, jobs: Sequence[BriefRecord]) -> RunSummary:
        summary = RunSummary("gen-outputs", pending=len(jobs))
        watch = self._watch(len(jobs))

        def handle(outcome: _OutputOutcome) -> bool:
            summary.repaired += int(outcome.repaired)
            return self._write(summary, watch, outcome.item, self.files.outputs)

        run_jobs(jobs, self.make_output, handle, self.teacher.concurrency)
        return summary

    # -- critique -----------------------------------------------------------------------

    def score(
        self, record: Record, round_: Literal[1, 2]
    ) -> tuple[CritiqueScores | None, list[CritiqueEntry]]:
        messages = critique_messages(
            self.ctx,
            archetype=record.archetype,
            brief=record.brief,
            answers=record.answers,
            output=record.output,
            complexity=record.taxonomy.complexity if record.taxonomy else None,
        )
        entries: list[CritiqueEntry] = []
        for attempt in range(2):
            result = self.teacher.call(
                "critique", messages, seed=self._seed(record.id, "critique", round_, attempt)
            )
            try:
                scores = parse_critique(result.text)
            except CritiqueParseError as exc:
                entries.append(
                    CritiqueEntry(
                        id=record.id, round=round_, parse_error=str(exc), created_at=self.clock()
                    )
                )
                continue
            entries.append(
                CritiqueEntry(id=record.id, round=round_, scores=scores, created_at=self.clock())
            )
            return scores, entries
        return None, entries

    @staticmethod
    def _scored(record: Record, scores: CritiqueScores) -> Record:
        quality = record.quality.model_copy(update={"critique_score": float(scores.overall)})
        return record.model_copy(update={"quality": quality})

    @staticmethod
    def _score_errors(scores: CritiqueScores) -> list[str]:
        return [f"overall {scores.overall}/5", *scores.low_scores(), *scores.problems]

    def critique_one(self, record: Record) -> _CritiqueOutcome:
        if record.special_case in NOTICE_CASES:
            return _CritiqueOutcome(record, [])
        scores, entries = self.score(record, 1)

        def reject(reason: RejectReason, errors: Sequence[str], output: str) -> _CritiqueOutcome:
            rejection = self._reject(
                record.id,
                "critique",
                reason,
                errors,
                archetype=record.archetype,
                special_case=record.special_case,
                brief=record.brief,
                output=output,
            )
            return _CritiqueOutcome(rejection, entries)

        if scores is None:
            return reject("parse_failed", [e.parse_error or "" for e in entries], record.output)
        if scores.keep:
            return _CritiqueOutcome(self._scored(record, scores), entries)
        if scores.overall != 3:
            return reject("critique", self._score_errors(scores), record.output)

        brief = BriefRecord.of(record)
        messages, seed_ids = self._messages_for(brief)
        rewrite = [
            *messages,
            {"role": "assistant", "content": record.output},
            rewrite_message(scores.problems),
        ]
        result = self.teacher.call("output", rewrite, seed=self._seed(record.id, "rewrite"))
        text = result.text.strip()
        rewritten, errors = self._candidate(
            brief, text, seed_ids, f"{PROMPT_OUTPUT}+{PROMPT_REWRITE}"
        )
        if result.truncated:
            errors = [*errors, "the output was cut off at max_tokens"]
            rewritten = None
        if rewritten is None:
            return reject("validator", errors, text)
        second, more = self.score(rewritten, 2)
        entries.extend(more)
        if second is None:
            return reject("parse_failed", [e.parse_error or "" for e in more], text)
        if second.keep:
            return _CritiqueOutcome(self._scored(rewritten, second), entries, rewritten=True)
        return reject("critique", self._score_errors(second), text)

    def critique_jobs(self) -> list[Record]:
        if not self.files.outputs.is_file():
            return []
        done = _ids(self.files.candidates, Record) | self._rejected_ids("critique")
        return [r for r in read_jsonl(self.files.outputs, Record) if r.id not in done]

    def estimate_critique(self, jobs: Sequence[Record]) -> Estimate:
        teacher_jobs = [job for job in jobs if job.special_case not in NOTICE_CASES]
        messages = [
            critique_messages(
                self.ctx,
                archetype=job.archetype,
                brief=job.brief,
                answers=job.answers,
                output=job.output,
                complexity=job.taxonomy.complexity if job.taxonomy else None,
            )
            for job in teacher_jobs
        ]
        est = self.cfg.teacher.stages.critique.est_output_tokens
        return Estimate(
            "critique",
            len(jobs),
            len(teacher_jobs),
            len(teacher_jobs) * 5,
            sum(estimate_tokens(m) for m in messages),
            est * len(teacher_jobs),
            messages[:3],
            ["Worst case per item: 2 scoring tries, 1 rewrite and 2 more scoring tries."],
        )

    def critique(self, jobs: Sequence[Record]) -> RunSummary:
        summary = RunSummary("critique", pending=len(jobs))
        watch = self._watch(len(jobs))

        def handle(outcome: _CritiqueOutcome) -> bool:
            for entry in outcome.entries:
                append_jsonl(self.files.critiques, entry)
            summary.rewritten += int(outcome.rewritten)
            return self._write(summary, watch, outcome.item, self.files.candidates)

        run_jobs(jobs, self.critique_one, handle, self.teacher.concurrency)
        return summary
