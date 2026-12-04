"""Every filesystem path the project uses. Nothing else in the code base builds paths by hand."""

from __future__ import annotations

from pathlib import Path


def find_project_root(start: Path) -> Path:
    """Walk up from ``start`` to the first folder holding ``pyproject.toml`` and ``src/brx``."""
    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "src" / "brx").is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not find the BRX-1 project root above {start}. "
        "Run brx from inside a clone of the repository."
    )


ROOT: Path = find_project_root(Path(__file__).resolve().parent)

# Top-level folders
CONFIGS: Path = ROOT / "configs"
PROMPTS: Path = ROOT / "prompts"
SCHEMAS: Path = ROOT / "schemas"
DATA: Path = ROOT / "data"
NOTEBOOKS: Path = ROOT / "notebooks"
OLLAMA: Path = ROOT / "ollama"
REPORTS: Path = ROOT / "reports"
RUNS: Path = ROOT / "runs"
MODELS: Path = ROOT / "models"
ARCHIVE: Path = ROOT / "archive"
DOCS: Path = ROOT / "docs"
TESTS: Path = ROOT / "tests"

# Data sub-folders
DATA_SEED: Path = DATA / "seed"
DATA_PROBES: Path = DATA / "probes"
DATA_RAW: Path = DATA / "raw"
DATA_INTERIM: Path = DATA / "interim"
DATA_PROCESSED: Path = DATA / "processed"
DATA_SPLITS: Path = DATA / "splits"
DATA_REVIEW: Path = DATA / "review"
RAW_CACHE: Path = DATA_RAW / "cache"
SPEND_LOG: Path = DATA_RAW / "spend.jsonl"
SPLITS_MANIFEST: Path = DATA_SPLITS / "manifest.json"

# Phase 2 generation files (spec 11.3)
SEED_FILE: Path = DATA_SEED / "seed_examples.jsonl"
BRIEFS: Path = DATA_RAW / "briefs.jsonl"
OUTPUTS: Path = DATA_RAW / "outputs.jsonl"
CRITIQUES: Path = DATA_RAW / "critiques.jsonl"
REJECTED: Path = DATA_RAW / "rejected.jsonl"
CANDIDATES: Path = DATA_INTERIM / "candidates.jsonl"
TEACHER_MODELFILE: Path = OLLAMA / "teacher.Modelfile"

# Files
BASE_CONFIG: Path = CONFIGS / "base.yaml"
DATA_CONFIG: Path = CONFIGS / "data.yaml"
SYSTEM_PROMPT: Path = PROMPTS / "system_brx1.txt"
ENV_FILE: Path = ROOT / ".env"
ENV_EXAMPLE: Path = ROOT / ".env.example"

# Folders that are git-ignored and created on demand.
GENERATED_DIRS: tuple[Path, ...] = (
    DATA_RAW,
    DATA_INTERIM,
    DATA_PROCESSED,
    RUNS,
    MODELS,
    ARCHIVE,
)


def ensure_dir(path: Path) -> Path:
    """Create ``path`` (and parents) if missing and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_generated_dirs() -> None:
    """Create every git-ignored working folder."""
    for directory in GENERATED_DIRS:
        ensure_dir(directory)


def relative_to_root(path: Path) -> str:
    """Show a path relative to the project root when possible, using forward slashes."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()
