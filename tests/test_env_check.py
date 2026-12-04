import sys
from pathlib import Path

from rich.console import Console

from brx.env_check import (
    CheckResult,
    Status,
    check_disk,
    check_env_file,
    check_python,
    overall_ok,
    results_table,
)

KEYS = ["HF_TOKEN", "TEACHER_MODEL", "JUDGE_MODEL"]


def test_env_file_missing_fails(tmp_path: Path) -> None:
    result = check_env_file(tmp_path / ".env", KEYS)
    assert result.status is Status.FAIL


def test_env_file_never_shows_values(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    fake = "HF_TOKEN=hf_supersecretvalue\n"  # pragma: allowlist secret
    env.write_text(fake + "TEACHER_MODEL=\nJUDGE_MODEL=judge\n", encoding="utf-8")
    result = check_env_file(env, KEYS)
    assert result.status is Status.PASS
    assert "supersecret" not in result.detail
    assert "=judge" not in result.detail
    assert "HF_TOKEN=set" in result.detail
    assert "TEACHER_MODEL=empty" in result.detail


def test_env_file_missing_key_fails(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("HF_TOKEN=\n", encoding="utf-8")
    result = check_env_file(env, KEYS)
    assert result.status is Status.FAIL
    assert "TEACHER_MODEL=missing" in result.detail


def test_disk_threshold(tmp_path: Path) -> None:
    assert check_disk(tmp_path, 0.001).status is Status.PASS
    assert check_disk(tmp_path, 10**9).status is Status.FAIL


def test_python_version_check() -> None:
    current = f"{sys.version_info.major}.{sys.version_info.minor}"
    assert check_python(current).status is Status.PASS
    assert check_python("2.7").status is Status.FAIL


def test_overall_ok_allows_warnings() -> None:
    results = [CheckResult("a", Status.PASS, ""), CheckResult("b", Status.WARN, "")]
    assert overall_ok(results)
    assert not overall_ok([*results, CheckResult("c", Status.FAIL, "")])


def test_results_table_renders() -> None:
    console = Console(record=True, width=120)
    console.print(results_table([CheckResult("Python version", Status.PASS, "3.12.14")]))
    text = console.export_text()
    assert "Python version" in text
    assert "PASS" in text
