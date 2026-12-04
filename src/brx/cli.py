"""The ``brx`` command-line tool. Terminal only: no server, no UI, no open ports."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer
from rich.markup import escape

from brx import __version__, paths
from brx.config import ConfigError, load_base_config
from brx.logging_utils import console, get_logger, setup_logging

if TYPE_CHECKING:
    from brx.data.generate import Estimate, Pipeline, RunSummary

app = typer.Typer(
    name="brx",
    help="BRX-1 pipeline: dataset, evaluation, QLoRA fine-tuning, export and publishing.",
    no_args_is_help=True,
    add_completion=False,
)
env_app = typer.Typer(help="Check that this machine can run the pipeline.", no_args_is_help=True)
app.add_typer(env_app, name="env")
data_app = typer.Typer(
    help="Dataset tools: versions, validation, probes, generation and stats.", no_args_is_help=True
)
app.add_typer(data_app, name="data")

VerboseOption = Annotated[bool, typer.Option("--verbose", "-v", help="Show debug-level logs.")]
ConfigOption = Annotated[
    Path,
    typer.Option(
        "--config",
        "-c",
        help="Project config file.",
        dir_okay=False,
        show_default=True,
    ),
]


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"brx {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    verbose: VerboseOption = False,
    version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_version_callback, is_eager=True, help="Print the version."
        ),
    ] = False,
) -> None:
    setup_logging(verbose)


@env_app.command("check")
def env_check(
    config: ConfigOption = paths.BASE_CONFIG,
    skip_gpu: Annotated[
        bool,
        typer.Option("--skip-gpu", help="Skip torch, bitsandbytes, Unsloth and tiny-model checks."),
    ] = False,
    verbose: VerboseOption = False,
) -> None:
    """Run the Phase 0 smoke tests and print a PASS / WARN / FAIL table."""
    if verbose:
        setup_logging(True)
    from brx.env_check import overall_ok, results_table, run_checks

    log = get_logger("cli")
    try:
        cfg = load_base_config(config)
    except ConfigError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=2) from exc

    with console.status(
        "Running environment checks (the tiny-model test downloads ~300 MB once)..."
    ):
        results = run_checks(cfg, include_gpu=not skip_gpu)
    console.print(results_table(results))
    if overall_ok(results):
        console.print("[bold green]Environment OK.[/]")
        return
    console.print("[bold red]Environment check failed.[/] See docs/troubleshooting.md.")
    raise typer.Exit(code=1)


@data_app.command("stack-versions")
def data_stack_versions(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Version sources file.", dir_okay=False),
    ] = paths.CONFIGS / "stack_sources.yaml",
    write: Annotated[
        bool, typer.Option("--write", help="Overwrite configs/stack_versions.yaml.")
    ] = False,
    verbose: VerboseOption = False,
) -> None:
    """Look up current major.minor versions on npm, PyPI and endoflife.date (free, read-only)."""
    if verbose:
        setup_logging(True)
    from datetime import date

    from rich.table import Table

    from brx.data import stack_versions as sv
    from brx.meta import now_ist

    log = get_logger("cli")
    try:
        sources = sv.load_sources(config)
    except ConfigError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=2) from exc
    today: date = now_ist().date()
    with console.status("Querying registries..."), sv.make_client() as client:
        versions = sv.fetch_versions(sources, client, today)
    table = Table(title=f"Stack versions (checked {versions.checked_on})")
    table.add_column("Group")
    table.add_column("Key")
    table.add_column("Version")
    for group in ("javascript", "python", "services"):
        for key, value in getattr(versions, group).items():
            table.add_row(group, key, value)
    console.print(table)
    if write:
        target = sv.write_stack_versions(versions)
        console.print(f"Wrote {paths.relative_to_root(target)}")
    else:
        console.print("Dry view only. Add --write to update configs/stack_versions.yaml.")


JsonlArgument = Annotated[
    Path,
    typer.Argument(help="A JSONL file of dataset records.", exists=True, dir_okay=False),
]


@data_app.command("validate")
def data_validate(
    file: JsonlArgument,
    seeds: Annotated[
        bool, typer.Option("--seeds", help="Also check seed-file rules (count per archetype).")
    ] = False,
    show_warnings: Annotated[
        bool, typer.Option("--warnings", help="List warnings as well as errors.")
    ] = False,
    verbose: VerboseOption = False,
) -> None:
    """Validate every record: schema, user turn, output format, length and pinned versions."""
    if verbose:
        setup_logging(True)
    from rich.table import Table

    from brx.config import load_data_config
    from brx.data.checks import check_records, seed_set_problems
    from brx.records import JsonlError, Record, read_jsonl

    log = get_logger("cli")
    try:
        records = read_jsonl(file, Record)
        reports = check_records(records)
        per_archetype = load_data_config().seeds.per_archetype
    except (JsonlError, ConfigError) as exc:
        log.error("%s", exc)
        raise typer.Exit(code=2) from exc

    table = Table(title=f"{paths.relative_to_root(file)}: {len(records)} records")
    for column in ("ID", "Archetype", "Case", "Tokens", "Result", "Problems"):
        table.add_column(column)
    for report in reports:
        problems = report.errors + (report.warnings if show_warnings else [])
        table.add_row(
            report.id,
            report.archetype,
            report.special_case or "-",
            str(report.token_count),
            "[green]ok[/]" if report.ok else "[red]FAIL[/]",
            escape("\n".join(problems)) if problems else "-",
        )
    console.print(table)
    method = reports[0].token_method if reports else "chars/4"
    console.print(f"Token counts use {method}.")

    failed = [r for r in reports if not r.ok]
    set_problems = seed_set_problems(records, per_archetype) if seeds else []
    for problem in set_problems:
        console.print(f"[red]seed set:[/] {problem}")
    pending = sum(1 for r in records if r.quality.human_review == "pending")
    if pending:
        console.print(f"{pending} record(s) still wait for human review.")
    if failed or set_problems:
        console.print(f"[bold red]{len(failed)} of {len(records)} records failed.[/]")
        raise typer.Exit(code=1)
    console.print(f"[bold green]All {len(records)} records passed.[/]")


@data_app.command("probes")
def data_probes(
    folder: Annotated[
        Path, typer.Option("--dir", help="Probe folder.", file_okay=False)
    ] = paths.DATA_PROBES,
    verbose: VerboseOption = False,
) -> None:
    """Check the hand-written probe files: required counts, unique ids and renderable briefs."""
    if verbose:
        setup_logging(True)
    from rich.table import Table

    from brx.config import load_data_config
    from brx.data.checks import check_probe_files

    log = get_logger("cli")
    try:
        counts = load_data_config().probes.counts
    except ConfigError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=2) from exc
    reports = check_probe_files(counts, folder)
    table = Table(title="Probe files (never used for training)")
    for column in ("File", "Probes", "Required", "Result", "Problems"):
        table.add_column(column)
    for report in reports:
        table.add_row(
            f"{report.name}.jsonl",
            str(report.found),
            str(report.expected),
            "[green]ok[/]" if report.ok else "[red]FAIL[/]",
            escape("\n".join(report.errors)) or "-",
        )
    console.print(table)
    if not all(report.ok for report in reports):
        raise typer.Exit(code=1)
    console.print(f"[bold green]All {sum(r.found for r in reports)} probes are in place.[/]")


@data_app.command("show")
def data_show(
    file: JsonlArgument,
    record_id: Annotated[str, typer.Option("--id", help="Record id, such as seed-001.")],
) -> None:
    """Print one record as the model sees it: the user turn, then the expected output."""
    from rich.panel import Panel
    from rich.text import Text

    from brx.records import JsonlError, Record, read_jsonl
    from brx.render import build_user_turn

    log = get_logger("cli")
    try:
        records = read_jsonl(file, Record)
    except JsonlError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=2) from exc
    match = next((r for r in records if r.id == record_id), None)
    if match is None:
        log.error("No record with id %s in %s", record_id, file)
        raise typer.Exit(code=1)
    review = match.quality.human_review
    user_turn = build_user_turn(match.archetype, match.brief, match.answers)
    console.print(Panel(Text(user_turn), title=f"{match.id} user turn"))
    console.print(Panel(Text(match.output), title=f"{match.id} output (review: {review})"))


@data_app.command("export-schema")
def data_export_schema() -> None:
    """Regenerate schemas/record.schema.json from the Record model."""
    from brx.records import write_record_schema

    target = write_record_schema()
    console.print(f"Wrote {paths.relative_to_root(target)}")


# ---------------------------------------------------------------------------
# Phase 2: synthetic data generation
# ---------------------------------------------------------------------------

DryRunOption = Annotated[
    bool,
    typer.Option("--dry-run", help="Show calls, tokens, cost, time and 3 prompts; call nothing."),
]
YesOption = Annotated[
    bool, typer.Option("--yes", help="Confirm a paid (hosted) teacher run without a prompt.")
]
LimitOption = Annotated[
    int | None, typer.Option("--limit", min=1, help="Process at most this many pending items.")
]


def _pipeline() -> Pipeline:
    """Load the data config, teacher and pipeline, or exit with a clear message."""
    from brx.config import load_data_config
    from brx.data.generate import GenerationError, Pipeline
    from brx.data.prompts import PromptError
    from brx.providers.teacher import build_teacher

    log = get_logger("cli")
    try:
        cfg = load_data_config()
        pipeline = Pipeline(cfg, build_teacher(cfg))
    except (ConfigError, GenerationError, PromptError) as exc:
        log.error("%s", exc)
        raise typer.Exit(code=2) from exc
    teacher = pipeline.teacher
    endpoint = getattr(teacher.provider, "endpoint", None)
    where = "local, ₹0" if teacher.guard.is_local else "hosted, may cost money"
    if endpoint is not None:
        console.print(f"Teacher: {teacher.model} at {endpoint.base_url} ({where})")
    return pipeline


def _print_estimate(estimate: Estimate, pipeline: Pipeline) -> None:
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    guard = pipeline.teacher.guard
    table = Table(title=f"{estimate.stage} --dry-run (no teacher calls made)")
    table.add_column("Item")
    table.add_column("Value", justify="right")
    table.add_row("Pending items", str(estimate.jobs))
    table.add_row("Teacher calls (expected)", str(estimate.calls))
    table.add_row("Teacher calls (worst case)", str(estimate.calls_max))
    table.add_row("Input tokens (chars/4)", f"{estimate.input_tokens:,}")
    table.add_row("Output tokens (estimate)", f"{estimate.output_tokens:,}")
    cost = guard.cost(estimate.input_tokens, estimate.output_tokens)
    table.add_row("Cost", "₹0 / $0 (local)" if guard.is_local else f"${cost:.2f}")
    table.add_row("Budget left", f"${max(guard.max_usd - guard.spent_usd, 0):.2f}")
    if guard.is_local:
        speed = pipeline.cfg.teacher.local_speed
        hours = (
            estimate.input_tokens / speed.prompt_tokens_per_s
            + estimate.output_tokens / speed.output_tokens_per_s
        ) / 3600
        table.add_row("Time (local estimate)", f"{hours:.1f} h")
    console.print(table)
    for note in estimate.notes:
        console.print(f"- {escape(note)}")
    for number, messages in enumerate(estimate.samples, start=1):
        if number == 1:
            body = "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in messages)
        else:
            body = f"[{messages[-1]['role']}]\n{messages[-1]['content']}"
            if len(messages) > 1:
                body = f"(same system prompt and {len(messages) - 2} few-shot turns)\n\n" + body
        console.print(Panel(Text(body), title=f"Sample prompt {number}"))


def _confirm_paid(pipeline: Pipeline, yes: bool) -> None:
    if pipeline.teacher.guard.is_local or yes:
        return
    if not typer.confirm("This hosted teacher costs money. Run it now?", default=False):
        raise typer.Exit(code=1)


def _finish(stage: str, summary: RunSummary, pipeline: Pipeline, inputs: list[Path]) -> None:
    from rich.table import Table

    from brx.meta import write_meta

    teacher = pipeline.teacher
    table = Table(title=f"{stage} summary")
    table.add_column("Item")
    table.add_column("Value", justify="right")
    table.add_row("Pending at start", str(summary.pending))
    table.add_row("Written", str(summary.written))
    for reason, count in sorted(summary.rejected.items()):
        table.add_row(f"Rejected: {reason}", str(count))
    if summary.repaired:
        table.add_row("Fixed by the repair request", str(summary.repaired))
    if summary.rewritten:
        table.add_row("Kept after a rewrite", str(summary.rewritten))
    stats = teacher.stats.as_dict()
    table.add_row("Teacher calls (new / cached)", f"{stats['calls']} / {stats['cache_hits']}")
    table.add_row("Tokens in / out", f"{stats['input_tokens']:,} / {stats['output_tokens']:,}")
    table.add_row("Teacher time", f"{stats['seconds'] / 60:.1f} min")
    if teacher.guard.is_local:
        table.add_row("Money spent", "₹0 / $0 (local)")
    else:
        table.add_row("Money spent (all runs)", f"${teacher.guard.spent_usd:.4f}")
    console.print(table)
    if stats["reasoning_leaks"]:
        console.print(
            f"[yellow]{stats['reasoning_leaks']} replies carried thinking text; check "
            "teacher.extra_body in configs/data.yaml.[/]"
        )
    endpoint = getattr(teacher.provider, "endpoint", None)
    write_meta(
        paths.DATA_RAW,
        filename=f"meta_{stage.replace('-', '_')}.json",
        command=f"brx data {stage}",
        config={"data_config": paths.relative_to_root(paths.DATA_CONFIG)},
        inputs=[path for path in inputs if path.is_file()],
        extra={
            "summary": summary.as_dict(),
            "teacher": {
                "model": teacher.model,
                "base_url": getattr(endpoint, "base_url", None),
                "local": teacher.guard.is_local,
                **stats,
            },
        },
    )
    if summary.stopped:
        console.print(f"[bold red]Stopped:[/] {escape(summary.stopped)}")
        raise typer.Exit(code=3)


def _run_stage[T](stage: str, run: Callable[..., T], *args: object) -> T:
    from brx.data.generate import GenerationError
    from brx.data.prompts import PromptError
    from brx.providers.base import ProviderError

    log = get_logger("cli")
    try:
        return run(*args)
    except (ProviderError, GenerationError, PromptError) as exc:
        log.error("%s failed: %s", stage, exc)
        console.print(
            "Finished items are saved; rerun the same command to continue. If the teacher is "
            "local, check that Ollama is running (ollama list) and see docs/troubleshooting.md."
        )
        raise typer.Exit(code=1) from exc


@data_app.command("teacher-check")
def data_teacher_check(verbose: VerboseOption = False) -> None:
    """Check the teacher: endpoint, model, a tiny call, speed and whether thinking is off."""
    if verbose:
        setup_logging(True)
    from brx.config import load_data_config
    from brx.providers.base import ProviderError
    from brx.providers.openai_compat import OpenAICompatProvider, read_env, resolve_endpoint

    log = get_logger("cli")
    try:
        cfg = load_data_config()
    except ConfigError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=2) from exc
    env = read_env()
    for key in ("TEACHER_BASE_URL", "TEACHER_MODEL", "TEACHER_API_KEY"):
        console.print(f"{key}: {'set' if env.get(key) else 'empty (using configs/data.yaml)'}")
    endpoint = resolve_endpoint(cfg.teacher, env)
    console.print(f"Endpoint: {endpoint.base_url} ({'local' if endpoint.is_local else 'hosted'})")
    console.print(f"Model: {endpoint.model}")
    stage = cfg.teacher.stages.answers
    with OpenAICompatProvider(
        endpoint, timeout_s=cfg.teacher.request_timeout_s, max_attempts=2
    ) as provider:
        try:
            models = provider.list_models()
            # Ollama lists an untagged model name with an implicit ":latest" tag.
            if endpoint.model not in models and f"{endpoint.model}:latest" not in models:
                log.error(
                    "Model %s is not served at %s. Available: %s",
                    endpoint.model,
                    endpoint.base_url,
                    ", ".join(models) or "none",
                )
                raise typer.Exit(code=1)
            with console.status("Sending one small request..."):
                result = provider.chat(
                    [{"role": "user", "content": "Reply with exactly: ready"}],
                    temperature=stage.temperature,
                    max_tokens=stage.max_tokens,
                    seed=1,
                    extra=dict(cfg.teacher.extra_body),
                )
        except ProviderError as exc:
            log.error("Teacher check failed: %s", exc)
            raise typer.Exit(code=1) from exc
    speed = result.output_tokens / result.latency_s if result.latency_s else 0.0
    console.print(f"Reply: {escape(result.text.strip()[:80])!r}")
    console.print(
        f"Latency {result.latency_s:.1f} s, {result.input_tokens} tokens in, "
        f"{result.output_tokens} out ({speed:.1f} tokens/s including load time)"
    )
    if result.reasoning_chars or "<think>" in result.text:
        console.print("[bold red]Thinking is ON.[/] Fix teacher.extra_body in configs/data.yaml.")
        raise typer.Exit(code=1)
    console.print("[bold green]Teacher OK, thinking is off.[/]")


@data_app.command("gen-briefs")
def data_gen_briefs(
    n: Annotated[
        int | None, typer.Option("--n", min=1, help="Plan size (default generation.plan_size).")
    ] = None,
    limit: LimitOption = None,
    dry_run: DryRunOption = False,
    yes: YesOption = False,
    verbose: VerboseOption = False,
) -> None:
    """Write realistic briefs and ANSWERS blocks for the taxonomy plan (data/raw/briefs.jsonl)."""
    if verbose:
        setup_logging(True)
    pipeline = _pipeline()
    plan = n or pipeline.cfg.generation.plan_size
    jobs = _run_stage("gen-briefs", pipeline.brief_jobs, plan)
    jobs = jobs[:limit] if limit else jobs
    if dry_run:
        _print_estimate(pipeline.estimate_briefs(jobs), pipeline)
        return
    _confirm_paid(pipeline, yes)
    summary = _run_stage("gen-briefs", pipeline.gen_briefs, jobs)
    _finish("gen-briefs", summary, pipeline, [paths.DATA_CONFIG])


@data_app.command("gen-special")
def data_gen_special(
    dry_run: DryRunOption = False,
    yes: YesOption = False,
    verbose: VerboseOption = False,
) -> None:
    """Add the injection, out-of-scope, harmful and vague briefs to data/raw/briefs.jsonl."""
    if verbose:
        setup_logging(True)
    pipeline = _pipeline()
    jobs = _run_stage("gen-special", pipeline.special_jobs)
    if dry_run:
        _print_estimate(pipeline.estimate_special(jobs), pipeline)
        return
    _confirm_paid(pipeline, yes)
    summary = _run_stage("gen-special", pipeline.gen_special, jobs)
    _finish("gen-special", summary, pipeline, [paths.DATA_CONFIG])


@data_app.command("gen-outputs")
def data_gen_outputs(
    limit: LimitOption = None,
    dry_run: DryRunOption = False,
    yes: YesOption = False,
    verbose: VerboseOption = False,
) -> None:
    """Write the teacher's output for each pending brief, validate it, and repair once if needed."""
    if verbose:
        setup_logging(True)
    pipeline = _pipeline()
    jobs = _run_stage("gen-outputs", pipeline.output_jobs)
    jobs = jobs[:limit] if limit else jobs
    if dry_run:
        _print_estimate(pipeline.estimate_outputs(jobs), pipeline)
        return
    _confirm_paid(pipeline, yes)
    summary = _run_stage("gen-outputs", pipeline.gen_outputs, jobs)
    _finish("gen-outputs", summary, pipeline, [paths.BRIEFS, paths.SEED_FILE])


@data_app.command("critique")
def data_critique(
    limit: LimitOption = None,
    dry_run: DryRunOption = False,
    yes: YesOption = False,
    verbose: VerboseOption = False,
) -> None:
    """Score every validated output; keep the good ones in data/interim/candidates.jsonl."""
    if verbose:
        setup_logging(True)
    pipeline = _pipeline()
    jobs = _run_stage("critique", pipeline.critique_jobs)
    jobs = jobs[:limit] if limit else jobs
    if dry_run:
        _print_estimate(pipeline.estimate_critique(jobs), pipeline)
        return
    _confirm_paid(pipeline, yes)
    summary = _run_stage("critique", pipeline.critique, jobs)
    _finish("critique", summary, pipeline, [paths.OUTPUTS])


@data_app.command("stats")
def data_stats(
    file: Annotated[
        Path | None,
        typer.Argument(
            help="Records to count (default: candidates, else outputs).", dir_okay=False
        ),
    ] = None,
) -> None:
    """Counts per taxonomy axis, minimum-count gaps, rejection reasons and critique scores."""
    from rich.table import Table

    from brx.config import load_data_config
    from brx.data.stats import collect_stats

    log = get_logger("cli")
    target = file or (paths.CANDIDATES if paths.CANDIDATES.is_file() else paths.OUTPUTS)
    if not target.is_file():
        log.error("No records yet at %s. Run brx data gen-outputs first.", target)
        raise typer.Exit(code=1)
    stats = collect_stats(target, load_data_config())
    console.print(f"{paths.relative_to_root(target)}: {stats.records} records")
    for title, counts in stats.tables().items():
        table = Table(title=title)
        table.add_column("Value")
        table.add_column("Count", justify="right")
        for key, value in counts.items():
            table.add_row(escape(str(key)), str(value))
        console.print(table)
    if stats.gaps:
        console.print("[yellow]Below the minimum counts:[/]")
        for gap in stats.gaps:
            console.print(f"- {escape(gap)}")
    else:
        console.print("[green]Every taxonomy minimum is met.[/]")


@data_app.command("sample")
def data_sample(
    file: JsonlArgument,
    count: Annotated[int, typer.Option("-n", min=1, help="How many records to show.")] = 5,
    seed: Annotated[int, typer.Option("--seed", help="Random seed for the pick.")] = 3407,
) -> None:
    """Show N random records as the model sees them (for the pilot review)."""
    import random

    from rich.panel import Panel
    from rich.text import Text

    from brx.records import JsonlError, Record, read_jsonl
    from brx.render import build_user_turn

    log = get_logger("cli")
    try:
        records = read_jsonl(file, Record)
    except JsonlError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=2) from exc
    picked = random.Random(seed).sample(records, min(count, len(records)))
    for record in picked:
        score = record.quality.critique_score
        title = f"{record.id} ({record.archetype}, critique {score if score else '-'})"
        user_turn = build_user_turn(record.archetype, record.brief, record.answers)
        console.print(Panel(Text(user_turn), title=f"{title} user turn"))
        console.print(Panel(Text(record.output), title=f"{record.id} output"))


if __name__ == "__main__":
    app()
