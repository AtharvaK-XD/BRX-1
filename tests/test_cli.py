import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from brx import __version__, paths
from brx.cli import app

runner = CliRunner()


@pytest.mark.parametrize("args", [["--help"], ["env", "--help"], ["env", "check", "--help"]])
def test_help_runs(args: list[str]) -> None:
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "Usage" in result.output


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_env_check_rejects_bad_config(tmp_path) -> None:
    bad = tmp_path / "base.yaml"
    bad.write_text("seed: not-a-number\n", encoding="utf-8")
    result = runner.invoke(app, ["env", "check", "--skip-gpu", "--config", str(bad)])
    assert result.exit_code == 2


def test_env_check_help_lists_common_flags() -> None:
    result = runner.invoke(app, ["env", "check", "--help"])
    assert "--config" in result.output
    assert "--verbose" in result.output


SEED_FILE = str(paths.DATA_SEED / "seed_examples.jsonl")


def test_data_validate_passes_on_seeds() -> None:
    result = runner.invoke(app, ["data", "validate", SEED_FILE, "--seeds"])
    assert result.exit_code == 0, result.output
    assert "All 15 records passed" in result.output


def test_data_validate_fails_on_a_broken_record(tmp_path: Path) -> None:
    line = (paths.DATA_SEED / "seed_examples.jsonl").read_text(encoding="utf-8").splitlines()[0]
    record = json.loads(line)
    record["output"] = "Sure! " + record["output"].replace("React 19.3", "React 17.0")
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(record) + "\n", encoding="utf-8")
    result = runner.invoke(app, ["data", "validate", str(bad)])
    assert result.exit_code == 1, result.output
    assert "FAIL" in result.output


def test_data_validate_rejects_invalid_jsonl(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json\n", encoding="utf-8")
    result = runner.invoke(app, ["data", "validate", str(bad)])
    assert result.exit_code == 2


def test_data_probes_passes() -> None:
    result = runner.invoke(app, ["data", "probes"])
    assert result.exit_code == 0, result.output
    assert "All 50 probes" in result.output


def test_data_probes_fails_on_empty_folder(tmp_path: Path) -> None:
    result = runner.invoke(app, ["data", "probes", "--dir", str(tmp_path)])
    assert result.exit_code == 1


def test_data_show_prints_user_turn_and_output() -> None:
    result = runner.invoke(app, ["data", "show", SEED_FILE, "--id", "seed-001"])
    assert result.exit_code == 0, result.output
    assert "ARCHETYPE: coding_agent" in result.output
    assert "<verification_protocol>" in result.output


def test_data_show_unknown_id() -> None:
    result = runner.invoke(app, ["data", "show", SEED_FILE, "--id", "seed-999"])
    assert result.exit_code == 1
