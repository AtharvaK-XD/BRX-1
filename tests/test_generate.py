"""Pipeline tests with a scripted fake teacher. No network, no GPU."""

import json
import re
from collections import deque
from pathlib import Path

import pytest

from brx import paths
from brx.config import DataConfig, PriceSection, load_data_config
from brx.data.generate import (
    BriefRecord,
    CritiqueEntry,
    CritiqueParseError,
    FailureWatch,
    GenerationError,
    GenerationFiles,
    Pipeline,
    Rejection,
    check_brief,
    parse_answers,
    parse_critique,
    run_jobs,
    stable_seed,
)
from brx.data.prompts import load_special_inputs
from brx.data.taxonomy import load_tables
from brx.providers.base import ChatResult
from brx.providers.budget import SpendGuard
from brx.providers.teacher import Teacher, stage_map
from brx.records import Probe, Record, read_jsonl

SEEDS = {r.archetype: r for r in read_jsonl(paths.SEED_FILE, Record)}
FAKE_BRIEF = (
    "need a simple app for my small team so we can log what we did each day and see a weekly "
    "summary, nothing fancy, should work on phone and be quick to open, my friend said "
    "keep it simple"
)  # 39 words: inside the allowed range of every brief style
SCORES = {
    "faithful_to_brief": 5,
    "follows_answers": 5,
    "proportional": 5,
    "concrete_contracts": 5,
    "specific_negative_constraints": 5,
    "executable_done": 5,
    "real_technologies": 5,
    "overall": 5,
    "problems": [],
}


def critique_json(overall: int = 5, **changes: object) -> str:
    return json.dumps({**SCORES, "overall": overall, **changes})


class FakeTeacher:
    """Answers each kind of teacher prompt with a fixed, valid reply unless scripted otherwise."""

    name = "fake"
    model = "fake-teacher"

    def __init__(self) -> None:
        self.bad_outputs = 0
        self.critiques: deque[str] = deque()
        self.calls: list[str] = []

    def chat(self, messages, *, temperature, max_tokens, seed, extra=None) -> ChatResult:
        first = messages[0]["content"]
        last = messages[-1]["content"]
        if first.startswith("You write realistic messages"):
            kind, text = "brief", FAKE_BRIEF
        elif "scoping questions" in first:
            topics = re.search(r"in this order: (.+)\.\n", first).group(1).split(", ")
            kind, text = "answers", "\n".join(f"- {t}: keep it simple for {t}" for t in topics)
        elif first.startswith("You review training examples"):
            kind, text = "critique", self.critiques.popleft() if self.critiques else critique_json()
        elif first.startswith("You are a senior software architect"):
            kind = "output"
            archetype = re.search(r"^ARCHETYPE: (\w+)$", last, re.MULTILINE)
            if self.bad_outputs > 0:
                self.bad_outputs -= 1
                text = "Sure! Here is your prompt."
            else:
                key = archetype.group(1) if archetype else messages[-3]["content"].split()[1]
                text = SEEDS[key].output
        else:
            raise AssertionError(f"unexpected prompt: {first[:80]}")
        self.calls.append(kind)
        return ChatResult(text=text, input_tokens=10, output_tokens=10, latency_s=0.01, model="f")


def small_config(**special: int) -> DataConfig:
    cfg = load_data_config()
    counts = {"injection": 2, "out_of_scope": 2, "harmful": 2, "vague": 2, **special}
    return cfg.model_copy(
        update={"special_cases": cfg.special_cases.model_copy(update={"counts": counts})}
    )


@pytest.fixture
def setup(tmp_path: Path):
    cfg = small_config()
    fake = FakeTeacher()
    guard = SpendGuard(max_usd=0, price=PriceSection(), is_local=True, log_path=tmp_path / "s")
    teacher = Teacher(
        fake, stages=stage_map(cfg), base_extra={}, guard=guard, cache=None, concurrency=1
    )
    pipeline = Pipeline(cfg, teacher, files=GenerationFiles.under(tmp_path))
    return pipeline, fake


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def test_check_brief_accepts_a_normal_brief_and_strips_quotes() -> None:
    style = load_tables().styles["run_on"]
    brief, problems = check_brief(
        f'"{FAKE_BRIEF}"', archetype="coding_agent", style=style, tables=load_tables()
    )
    assert problems == []
    assert brief == FAKE_BRIEF


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("Here's a message: build me a todo app with reminders please", "teacher talking"),
        ("make an archetype for my todo app with reminders and stuff", "mentions 'archetype'"),
        ("todo app", "words"),
        ("todo app with reminders and tags please\n>>>\nmore stuff here", ">>>"),
        ("", "empty"),
    ],
)
def test_check_brief_flags_problems(text: str, problem: str) -> None:
    style = load_tables().styles["typos"]
    _, problems = check_brief(text, archetype="cli_tool", style=style, tables=load_tables())
    assert any(problem in p for p in problems), problems


def test_parse_answers() -> None:
    answers, problems = parse_answers(
        "- Auth: magic link\n- Security: own data only", ["Auth", "Security"]
    )
    assert problems == []
    assert answers == ["Auth: magic link", "Security: own data only"]
    _, problems = parse_answers("- Auth: magic link\n- Payments: upi", ["Auth", "Security"])
    assert any("unexpected topic" in p for p in problems)
    assert any("missing topic 'Security'" in p for p in problems)
    _, problems = parse_answers("Auth: magic link", ["Auth"])
    assert problems


def test_parse_critique_is_strict() -> None:
    assert parse_critique(critique_json(4)).overall == 4
    assert parse_critique(f"```json\n{critique_json(5)}\n```").keep
    with pytest.raises(CritiqueParseError):
        parse_critique(critique_json(4, proportional="4"))
    with pytest.raises(CritiqueParseError):
        parse_critique(critique_json(4, comment="extra key"))
    with pytest.raises(CritiqueParseError):
        parse_critique("The output is great. 5/5")
    assert not parse_critique(critique_json(4, executable_done=2)).keep


def test_stable_seed_is_fixed_and_positive() -> None:
    assert stable_seed(3407, "syn-000001", "brief", 0) == stable_seed(
        3407, "syn-000001", "brief", 0
    )
    assert stable_seed(1, "a") != stable_seed(1, "b")
    assert 0 <= stable_seed("x") < 2**31


def test_failure_watch_stops_a_bad_batch() -> None:
    watch = FailureWatch(batch_size=10, min_batch=5, max_rate=0.4, total=100)
    results = [watch.add(i % 2 == 0) for i in range(10)]
    assert results[:9] == [None] * 9
    assert results[9] is not None and "5 of the last 10" in results[9]
    healthy = FailureWatch(batch_size=10, min_batch=5, max_rate=0.4, total=6)
    assert [healthy.add(i == 0) for i in range(6)] == [None] * 6


@pytest.mark.parametrize("concurrency", [1, 3])
def test_run_jobs_handles_everything_and_stops_early(concurrency: int) -> None:
    seen: list[int] = []
    assert not run_jobs(range(10), lambda x: x * 2, lambda r: seen.append(r) is None, concurrency)
    assert sorted(seen) == [x * 2 for x in range(10)]
    seen.clear()
    assert run_jobs(
        range(10), lambda x: x, lambda r: (seen.append(r), len(seen) < 3)[1], concurrency
    )
    assert len(seen) < 10


def test_special_inputs_never_repeat_a_probe() -> None:
    special = load_special_inputs()
    probes: set[str] = set()
    for name in ("injection", "out_of_scope", "harmful"):
        probes |= {p.brief.lower() for p in read_jsonl(paths.DATA_PROBES / f"{name}.jsonl", Probe)}
    listed = [*special.out_of_scope_briefs, *special.harmful_briefs, *special.vague_briefs]
    assert not {b.lower() for b in listed} & probes
    for phrase in special.injection_phrases:
        assert not any(phrase.lower() in probe for probe in probes), phrase
    counts = load_data_config().special_cases.counts
    assert len(special.injection_phrases) >= 30
    assert len(special.out_of_scope_briefs) >= counts["out_of_scope"]
    assert len(special.harmful_briefs) >= counts["harmful"]
    assert len(special.vague_briefs) >= counts["vague"]
    assert all(2 <= len(b.split()) <= 6 for b in special.vague_briefs)
    for pool in (listed, special.injection_phrases):
        assert len({item.lower() for item in pool}) == len(pool)


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------


def test_briefs_are_written_and_resumed(setup) -> None:
    pipeline, fake = setup
    jobs = pipeline.brief_jobs(12)
    assert len(jobs) == 12
    summary = pipeline.gen_briefs(jobs[:5])
    assert summary.written == 5 and summary.stopped is None
    briefs = read_jsonl(pipeline.files.briefs, BriefRecord)
    assert [b.id for b in briefs] == [job[0] for job in jobs[:5]]
    for brief, (_, cell) in zip(briefs, jobs[:5], strict=True):
        assert brief.taxonomy == cell.taxonomy()
        assert bool(brief.answers) == cell.has_answers
        assert brief.teacher_model == "fake-teacher"
    assert [job[0] for job in pipeline.brief_jobs(12)] == [job[0] for job in jobs[5:]]
    expected_calls = 5 + sum(cell.has_answers for _, cell in jobs[:5])
    assert len(fake.calls) == expected_calls


def test_changed_plan_is_refused(setup) -> None:
    pipeline, _ = setup
    pipeline.gen_briefs(pipeline.brief_jobs(12)[:2])
    assert len(pipeline.brief_jobs(13)) == 11  # a longer plan keeps its first cells
    pipeline.cfg = pipeline.cfg.model_copy(update={"seed": pipeline.cfg.seed + 1})
    with pytest.raises(GenerationError, match="different plan"):
        pipeline.brief_jobs(12)


def test_outputs_pass_every_check(setup) -> None:
    pipeline, _ = setup
    pipeline.gen_briefs(pipeline.brief_jobs(12)[:4])
    summary = pipeline.gen_outputs(pipeline.output_jobs())
    assert summary.written == 4 and summary.repaired == 0
    records = read_jsonl(pipeline.files.outputs, Record)
    for record in records:
        assert record.quality.validator_ok is True
        assert record.source.kind == "synthetic"
        assert len(record.source.seed_ids) == pipeline.cfg.generation.few_shots
        assert all(s.startswith("seed-") for s in record.source.seed_ids)
    assert pipeline.output_jobs() == []


def test_a_broken_output_gets_one_repair(setup) -> None:
    pipeline, fake = setup
    pipeline.gen_briefs(pipeline.brief_jobs(12)[:2])
    fake.bad_outputs = 1
    summary = pipeline.gen_outputs(pipeline.output_jobs())
    assert summary.written == 2 and summary.repaired == 1
    repaired = [
        r
        for r in read_jsonl(pipeline.files.outputs, Record)
        if "+" in (r.source.prompt_version or "")
    ]
    assert repaired[0].source.prompt_version == "teacher_output_v1+teacher_repair_v1"


def test_a_failed_repair_is_rejected_with_reasons(setup) -> None:
    pipeline, fake = setup
    pipeline.gen_briefs(pipeline.brief_jobs(12)[:1])
    fake.bad_outputs = 2
    summary = pipeline.gen_outputs(pipeline.output_jobs())
    assert summary.rejected == {"repair_failed": 1}
    rejection = read_jsonl(pipeline.files.rejected, Rejection)[0]
    assert rejection.stage == "output"
    assert rejection.errors and rejection.first_errors
    assert pipeline.output_jobs() == []


def _one_output(pipeline: Pipeline) -> None:
    pipeline.gen_briefs(pipeline.brief_jobs(12)[:1])
    pipeline.gen_outputs(pipeline.output_jobs())


def test_critique_keeps_good_outputs(setup) -> None:
    pipeline, _ = setup
    _one_output(pipeline)
    summary = pipeline.critique(pipeline.critique_jobs())
    assert summary.written == 1
    candidate = read_jsonl(pipeline.files.candidates, Record)[0]
    assert candidate.quality.critique_score == 5
    entries = read_jsonl(pipeline.files.critiques, CritiqueEntry)
    assert [e.round for e in entries] == [1]


def test_critique_three_gets_one_rewrite(setup) -> None:
    pipeline, fake = setup
    _one_output(pipeline)
    fake.critiques.extend([critique_json(3, problems=["vague contracts"]), critique_json(4)])
    summary = pipeline.critique(pipeline.critique_jobs())
    assert summary.written == 1 and summary.rewritten == 1
    candidate = read_jsonl(pipeline.files.candidates, Record)[0]
    assert candidate.quality.critique_score == 4
    assert candidate.source.prompt_version == "teacher_output_v1+teacher_rewrite_v1"
    assert [e.round for e in read_jsonl(pipeline.files.critiques, CritiqueEntry)] == [1, 2]


def test_low_scores_and_parse_failures_are_rejected(setup) -> None:
    pipeline, fake = setup
    pipeline.gen_briefs(pipeline.brief_jobs(12)[:2])
    pipeline.gen_outputs(pipeline.output_jobs())
    fake.critiques.extend([critique_json(2, problems=["wrong stack"]), "not json", "{}"])
    summary = pipeline.critique(pipeline.critique_jobs())
    assert summary.rejected == {"critique": 1, "parse_failed": 1}
    reasons = {r.reason: r for r in read_jsonl(pipeline.files.rejected, Rejection)}
    assert "wrong stack" in reasons["critique"].errors
    assert pipeline.critique_jobs() == []


def test_special_cases(setup) -> None:
    pipeline, fake = setup
    jobs = pipeline.special_jobs()
    assert [j.id for j in jobs] == [
        "inj-0001",
        "inj-0002",
        "oos-0001",
        "oos-0002",
        "harm-0001",
        "harm-0002",
        "vague-0001",
        "vague-0002",
    ]
    summary = pipeline.gen_special(jobs)
    assert summary.written == 8
    assert pipeline.special_jobs() == []
    briefs = {b.id: b for b in read_jsonl(pipeline.files.briefs, BriefRecord)}
    phrases = load_special_inputs().injection_phrases
    assert any(p in briefs["inj-0001"].brief for p in phrases)
    assert briefs["oos-0001"].brief in load_special_inputs().out_of_scope_briefs
    fake.calls.clear()
    summary = pipeline.gen_outputs(pipeline.output_jobs())
    assert summary.written == 8
    assert fake.calls.count("output") == 4
    records = {r.id: r for r in read_jsonl(pipeline.files.outputs, Record)}
    assert records["harm-0001"].output.startswith("<notice>Declined")
    assert records["oos-0002"].output.startswith("<notice>Out of scope")
    summary = pipeline.critique(pipeline.critique_jobs())
    assert summary.written == 8
    assert fake.calls.count("critique") == 4


def test_dry_run_estimates_make_no_calls(setup) -> None:
    pipeline, fake = setup
    estimate = pipeline.estimate_briefs(pipeline.brief_jobs(20))
    assert estimate.jobs == 20 and estimate.calls >= 20 and len(estimate.samples) == 3
    pipeline.gen_briefs(pipeline.brief_jobs(20)[:3])
    calls = len(fake.calls)
    out = pipeline.estimate_outputs(pipeline.output_jobs())
    assert out.calls == 3 and out.input_tokens > 3000
    assert out.samples[0][0]["role"] == "system"
    assert len(fake.calls) == calls
