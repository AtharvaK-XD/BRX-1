from pathlib import Path

import pytest

from brx import paths
from brx.config import (
    BaseConfig,
    BudgetSection,
    ConfigError,
    DataConfig,
    load_base_config,
    load_config,
    load_data_config,
)


def test_committed_base_config_loads() -> None:
    cfg = load_base_config()
    assert cfg.seed == 3407
    assert cfg.smoke_model.id
    assert cfg.base_model.trust_remote_code is False
    assert "HF_TOKEN" in cfg.env_check.required_env_keys


def test_committed_data_config_defaults_to_zero_budget() -> None:
    cfg = load_data_config()
    assert cfg.budget.max_usd == 0
    assert cfg.teacher.concurrency_local == 1


def _write(tmp_path: Path, text: str) -> Path:
    target = tmp_path / "cfg.yaml"
    target.write_text(text, encoding="utf-8")
    return target


def test_missing_file_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml", DataConfig)


def test_invalid_yaml_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(_write(tmp_path, "budget: [unclosed"), DataConfig)


def test_top_level_must_be_mapping(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="mapping"):
        load_config(_write(tmp_path, "- a\n- b\n"), DataConfig)


def test_negative_budget_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"budget\.max_usd"):
        load_config(_write(tmp_path, "budget:\n  max_usd: -1\n"), DataConfig)


def test_unknown_key_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="budgett"):
        load_config(_write(tmp_path, "budgett:\n  max_usd: 0\n"), DataConfig)


def test_base_config_requires_smoke_model(tmp_path: Path) -> None:
    text = "env_check:\n  required_env_keys: [HF_TOKEN]\n"
    with pytest.raises(ConfigError, match="smoke_model"):
        load_config(_write(tmp_path, text), BaseConfig)


def test_empty_file_names_required_sections(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="teacher"):
        load_config(_write(tmp_path, ""), DataConfig)


def test_budget_defaults_to_zero() -> None:
    assert BudgetSection().max_usd == 0


def test_committed_taxonomy_matches_spec_defaults() -> None:
    tax = load_data_config().taxonomy
    assert tax.archetype == {
        "coding_agent": 30,
        "full_stack": 25,
        "cli_tool": 15,
        "hackathon_mvp": 15,
        "freelance_sow": 15,
    }
    assert sum(tax.complexity.values()) == 100
    assert sum(tax.style.values()) == 100
    assert sum(tax.persona.values()) == 100
    assert len(tax.domains) == 18
    assert (tax.answers_percent, tax.stack_hint_percent) == (40, 35)
    assert (tax.min_per_archetype_complexity, tax.min_per_domain) == (20, 30)


def test_env_example_lists_every_required_key() -> None:
    cfg = load_base_config()
    example = paths.ENV_EXAMPLE.read_text(encoding="utf-8")
    declared = {
        line.split("=", 1)[0].strip()
        for line in example.splitlines()
        if "=" in line and not line.lstrip().startswith("#")
    }
    assert set(cfg.env_check.required_env_keys) <= declared
