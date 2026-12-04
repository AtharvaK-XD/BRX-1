"""The ``brx`` command-line tool. Terminal only: no server, no UI, no open ports."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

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


if __name__ == "__main__":
    app()
