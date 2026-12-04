"""The ``brx`` command-line tool. Terminal only: no server, no UI, no open ports."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.markup import escape

from brx import __version__, paths
from brx.config import ConfigError, load_base_config
from brx.logging_utils import console, get_logger, setup_logging

app = typer.Typer(
    name="brx",
    help="BRX-1 pipeline: dataset, evaluation, QLoRA fine-tuning, export and publishing.",
    no_args_is_help=True,
    add_completion=False,
)
env_app = typer.Typer(help="Check that this machine can run the pipeline.", no_args_is_help=True)
app.add_typer(env_app, name="env")
data_app = typer.Typer(help="Dataset tools: versions, validation, seeds.", no_args_is_help=True)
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


if __name__ == "__main__":
    app()
