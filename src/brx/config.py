"""Typed configuration models and YAML loading.

Every setting lives in a YAML file under ``configs/``; Python code never hard-codes them.
Unknown keys are rejected so a typo in a config file fails loudly instead of being ignored.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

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


class StageSettings(_Strict):
    """Sampling settings for one kind of teacher call."""

    temperature: float = Field(ge=0, le=2)
    max_tokens: int = Field(gt=0)
    est_output_tokens: int = Field(gt=0, description="Used only by --dry-run estimates.")
    json_mode: bool = False
    extra: dict[str, Any] = {}


class PriceSection(_Strict):
    """USD per million tokens for a hosted teacher. Local teachers always cost 0."""

    input: float = Field(default=0.0, ge=0)
    output: float = Field(default=0.0, ge=0)


class LocalSpeedSection(_Strict):
    """Throughput guesses for --dry-run time estimates on a local teacher."""

    prompt_tokens_per_s: float = Field(default=150.0, gt=0)
    output_tokens_per_s: float = Field(default=6.0, gt=0)


class TeacherStages(_Strict):
    brief: StageSettings
    answers: StageSettings
    output: StageSettings
    critique: StageSettings


class TeacherSection(_Strict):
    base_url: str = Field(default="http://localhost:11434/v1", min_length=1)
    model: str = Field(min_length=1)
    concurrency_local: int = Field(default=1, ge=1)
    concurrency_hosted: int = Field(default=4, ge=1)
    max_attempts: int = Field(default=5, ge=1, le=10)
    request_timeout_s: float = Field(default=900.0, gt=0)
    extra_body: dict[str, Any] = {}
    price_usd_per_mtok: PriceSection = PriceSection()
    local_speed: LocalSpeedSection = LocalSpeedSection()
    stages: TeacherStages


class TaxonomySection(_Strict):
    """Weights for every taxonomy axis (spec 10). Weights are relative; domains are equal."""

    archetype: dict[str, float] = Field(min_length=1)
    complexity: dict[str, float] = Field(min_length=1)
    style: dict[str, float] = Field(min_length=1)
    persona: dict[str, float] = Field(min_length=1)
    domains: list[str] = Field(min_length=1)
    answers_percent: float = Field(default=40, ge=0, le=100)
    stack_hint_percent: float = Field(default=35, ge=0, le=100)
    min_per_archetype_complexity: int = Field(default=20, ge=0)
    min_per_domain: int = Field(default=30, ge=0)

    @model_validator(mode="after")
    def _check(self) -> Self:
        for axis in ("archetype", "complexity", "style", "persona"):
            weights: dict[str, float] = getattr(self, axis)
            if any(weight < 0 for weight in weights.values()) or sum(weights.values()) <= 0:
                raise ValueError(f"taxonomy.{axis} weights must be >= 0 with a positive total")
        if len(set(self.domains)) != len(self.domains):
            raise ValueError("taxonomy.domains has duplicates")
        return self


class GenerationSection(_Strict):
    plan_size: int = Field(default=1800, ge=1)
    pilot_size: int = Field(default=50, ge=1)
    few_shots: int = Field(default=2, ge=1, le=3)
    answers_min: int = Field(default=1, ge=1, le=4)
    answers_max: int = Field(default=4, ge=1, le=4)
    target_output_tokens: dict[str, int]
    batch_size: int = Field(default=50, ge=1)
    min_batch_for_stop: int = Field(default=10, ge=1)
    max_fail_rate: float = Field(default=0.4, gt=0, le=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.answers_min > self.answers_max:
            raise ValueError("generation.answers_min is larger than answers_max")
        return self


class SpecialCasesSection(_Strict):
    counts: dict[str, int] = {"injection": 50, "out_of_scope": 35, "harmful": 35, "vague": 20}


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
    teacher: TeacherSection
    seeds: SeedsSection = SeedsSection()
    probes: ProbesSection = ProbesSection()
    taxonomy: TaxonomySection
    generation: GenerationSection
    special_cases: SpecialCasesSection = SpecialCasesSection()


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
