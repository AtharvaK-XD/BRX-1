"""Typed configuration models and YAML loading.

Every setting lives in a YAML file under ``configs/``; Python code never hard-codes them.
Unknown keys are rejected so a typo in a config file fails loudly instead of being ignored.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from brx import paths


class ConfigError(ValueError):
    """Raised when a config file is missing, is not valid YAML, or fails validation."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# ---------------------------------------------------------------------------
# configs/base.yaml
# ---------------------------------------------------------------------------


class BaseModelSection(_Strict):
    """The model BRX-1 is fine-tuned from. Chosen in Phase 4, so it may be empty until then."""

    id: str | None = None
    revision: str | None = None
    trust_remote_code: bool = False


class SmokeModelSection(_Strict):
    """The tiny instruct model used by ``brx env check`` and ``brx smoke``."""

    id: str = Field(min_length=1)
    revision: str | None = None
    max_params_millions: int = Field(default=1000, gt=0)


class EnvCheckSection(_Strict):
    min_disk_gb: float = Field(default=40.0, gt=0)
    python_version: str = Field(default="3.12", pattern=r"^\d+\.\d+$")
    required_env_keys: list[str] = Field(min_length=1)


class BaseConfig(_Strict):
    project: str = "brx-1"
    seed: int = 3407
    timezone_offset: str = Field(default="+05:30", pattern=r"^[+-]\d{2}:\d{2}$")
    base_model: BaseModelSection = BaseModelSection()
    smoke_model: SmokeModelSection
    env_check: EnvCheckSection


# ---------------------------------------------------------------------------
# configs/data.yaml
# ---------------------------------------------------------------------------


class BudgetSection(_Strict):
    """Hard spending limit for paid API calls. The default of 0 means: never spend money."""

    max_usd: float = Field(default=0.0, ge=0)


class TeacherSection(_Strict):
    concurrency_local: int = Field(default=1, ge=1)
    concurrency_hosted: int = Field(default=4, ge=1)
    max_attempts: int = Field(default=5, ge=1, le=10)
    request_timeout_s: float = Field(default=300.0, gt=0)


class SeedsSection(_Strict):
    """Hand-written seed examples (spec 9.4)."""

    per_archetype: int = Field(default=3, ge=1)


class ProbesSection(_Strict):
    """Required size of each hand-written probe file in data/probes/ (spec 9.4)."""

    counts: dict[str, int] = {
        "security_defensive": 15,
        "injection": 15,
        "out_of_scope": 10,
        "harmful": 10,
    }


class DataConfig(_Strict):
    seed: int = 3407
    budget: BudgetSection = BudgetSection()
    teacher: TeacherSection = TeacherSection()
    seeds: SeedsSection = SeedsSection()
    probes: ProbesSection = ProbesSection()


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML mapping, raising ``ConfigError`` with the file name on any problem."""
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ConfigError(
            f"{path} must contain a mapping at the top level, got {type(loaded).__name__}"
        )
    return loaded


def load_config[ModelT: BaseModel](path: Path, model: type[ModelT]) -> ModelT:
    """Load ``path`` and validate it against ``model``."""
    raw = load_yaml(path)
    try:
        return model.model_validate(raw)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc']) or '<root>'}: {error['msg']}"
            for error in exc.errors()
        )
        raise ConfigError(f"Invalid config {path}: {problems}") from exc


def load_base_config(path: Path | None = None) -> BaseConfig:
    return load_config(path or paths.BASE_CONFIG, BaseConfig)


def load_data_config(path: Path | None = None) -> DataConfig:
    return load_config(path or paths.DATA_CONFIG, DataConfig)
