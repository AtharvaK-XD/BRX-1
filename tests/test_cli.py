import pytest
from typer.testing import CliRunner

from brx import __version__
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
