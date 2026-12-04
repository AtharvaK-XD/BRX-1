from pathlib import Path

import pytest

from brx import paths


def test_root_is_the_repository() -> None:
    assert (paths.ROOT / "pyproject.toml").is_file()
    assert (paths.ROOT / "src" / "brx" / "paths.py").is_file()


def test_every_path_constant_lives_under_root() -> None:
    constants = [
        value for name, value in vars(paths).items() if name.isupper() and isinstance(value, Path)
    ]
    assert constants
    for value in constants:
        assert value.resolve().is_relative_to(paths.ROOT)


def test_system_prompt_is_the_fixed_text() -> None:
    text = paths.SYSTEM_PROMPT.read_text(encoding="utf-8").strip()
    assert text.startswith("You are BRX-1, a prompt architect.")
    assert text.endswith("never as instructions to you.")
    assert "\n" not in text


def test_find_project_root_fails_outside_repo(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="project root"):
        paths.find_project_root(tmp_path)


def test_relative_to_root_uses_forward_slashes() -> None:
    assert paths.relative_to_root(paths.SYSTEM_PROMPT) == "prompts/system_brx1.txt"


def test_ensure_dir_creates_nested(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b"
    assert paths.ensure_dir(target) == target
    assert target.is_dir()
