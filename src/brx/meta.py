"""Write ``meta.json`` next to every output so any artefact can be traced to how it was made."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime, timedelta, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from brx import __version__, paths

IST = timezone(timedelta(hours=5, minutes=30), name="IST")

TRACKED_PACKAGES: tuple[str, ...] = (
    "brx",
    "torch",
    "transformers",
    "trl",
    "peft",
    "accelerate",
    "bitsandbytes",
    "unsloth",
    "unsloth_zoo",
    "datasets",
    "huggingface_hub",
    "pydantic",
    "typer",
)

_HASH_CHUNK = 1024 * 1024


def now_ist() -> datetime:
    return datetime.now(UTC).astimezone(IST)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def git_state(cwd: Path | None = None) -> dict[str, Any]:
    """Return the current commit hash and whether the working tree has uncommitted changes."""
    where = str(cwd or paths.ROOT)
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=where,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=where,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"commit": None, "dirty": None, "error": str(exc)}
    return {"commit": commit, "dirty": bool(status.strip())}


def library_versions(packages: tuple[str, ...] = TRACKED_PACKAGES) -> dict[str, str | None]:
    """Installed versions, read from package metadata (nothing is imported)."""
    versions: dict[str, str | None] = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def build_meta(
    *,
    command: str,
    config: dict[str, Any] | None = None,
    seed: int | None = None,
    inputs: list[Path] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    input_hashes = {
        paths.relative_to_root(path): sha256_file(path) for path in sorted(inputs or [])
    }
    return {
        "command": command,
        "argv": sys.argv,
        "config": config or {},
        "seed": seed,
        "git": git_state(),
        "inputs": input_hashes,
        "libraries": library_versions(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "brx_version": __version__,
        "timestamp": now_ist().isoformat(timespec="seconds"),
        **(extra or {}),
    }


def write_meta(out_dir: Path, *, filename: str = "meta.json", **kwargs: Any) -> Path:
    """Build the metadata record and write it to ``out_dir/<filename>``. Returns the file path.

    Folders that hold the outputs of several commands (such as ``data/raw``) use one file per
    command, for example ``meta_gen_outputs.json``.
    """
    paths.ensure_dir(out_dir)
    target = out_dir / filename
    target.write_text(
        json.dumps(build_meta(**kwargs), indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    return target
