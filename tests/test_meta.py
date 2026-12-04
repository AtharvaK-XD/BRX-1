import hashlib
import json
from pathlib import Path

from brx import meta


def test_sha256_file_matches_hashlib(tmp_path: Path) -> None:
    target = tmp_path / "x.txt"
    target.write_bytes(b"brx-1")
    assert meta.sha256_file(target) == hashlib.sha256(b"brx-1").hexdigest()


def test_write_meta_records_everything(tmp_path: Path) -> None:
    source = tmp_path / "input.jsonl"
    source.write_text('{"id": "a"}\n', encoding="utf-8")
    out = meta.write_meta(
        tmp_path / "out",
        command="brx test",
        config={"lr": 0.0002},
        seed=3407,
        inputs=[source],
    )
    record = json.loads(out.read_text(encoding="utf-8"))
    assert out.name == "meta.json"
    assert record["command"] == "brx test"
    assert record["config"] == {"lr": 0.0002}
    assert record["seed"] == 3407
    assert list(record["inputs"].values()) == [meta.sha256_file(source)]
    assert record["timestamp"].endswith("+05:30")
    assert "commit" in record["git"]
    assert record["libraries"]["pydantic"]


def test_library_versions_handles_missing_package() -> None:
    versions = meta.library_versions(("definitely-not-a-real-package-brx",))
    assert versions == {"definitely-not-a-real-package-brx": None}


def test_git_state_outside_repo_does_not_raise(tmp_path: Path) -> None:
    state = meta.git_state(tmp_path)
    assert "commit" in state
