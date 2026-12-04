"""``brx env check``: prove the machine can run the BRX-1 pipeline.

Each check returns a ``CheckResult``. Heavy libraries (torch, transformers, peft, bitsandbytes)
are imported inside the checks, so the rest of the CLI works on machines without a GPU stack.
Secret values from ``.env`` are never read into output: only "set", "empty" or "missing".
"""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from dotenv import dotenv_values
from rich.table import Table

from brx import paths
from brx.config import BaseConfig
from brx.logging_utils import get_logger

log = get_logger(__name__)


class Status(StrEnum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: Status
    detail: str


_STYLES = {Status.PASS: "bold green", Status.WARN: "bold yellow", Status.FAIL: "bold red"}


# ---------------------------------------------------------------------------
# Checks that need no GPU libraries
# ---------------------------------------------------------------------------


def check_python(expected: str) -> CheckResult:
    actual = f"{sys.version_info.major}.{sys.version_info.minor}"
    detail = f"{platform.python_version()} ({sys.executable})"
    status = Status.PASS if actual == expected else Status.FAIL
    if status is Status.FAIL:
        detail = f"expected {expected}.x, found {detail}"
    return CheckResult("Python version", status, detail)


def check_disk(path: Path, min_gb: float) -> CheckResult:
    free_gb = shutil.disk_usage(path).free / 1024**3
    status = Status.PASS if free_gb >= min_gb else Status.FAIL
    return CheckResult("Disk free", status, f"{free_gb:.1f} GB free (need >= {min_gb:.0f} GB)")


def check_env_file(env_file: Path, required_keys: list[str]) -> CheckResult:
    """Confirm ``.env`` exists and declares every expected key. Values are never shown."""
    if not env_file.is_file():
        return CheckResult(
            ".env file",
            Status.FAIL,
            f"{env_file.name} not found; copy .env.example to .env",
        )
    values = dotenv_values(env_file)
    states: list[str] = []
    missing: list[str] = []
    for key in required_keys:
        if key not in values:
            missing.append(key)
            states.append(f"{key}=missing")
        elif values[key]:
            states.append(f"{key}=set")
        else:
            states.append(f"{key}=empty")
    status = Status.FAIL if missing else Status.PASS
    return CheckResult(".env keys", status, ", ".join(states))


def check_ollama() -> CheckResult:
    binary = shutil.which("ollama")
    if binary is None:
        return CheckResult("ollama binary", Status.WARN, "not found (only needed in Phase 7)")
    try:
        result = subprocess.run(
            [binary, "--version"], capture_output=True, text=True, timeout=20, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return CheckResult("ollama binary", Status.WARN, f"found at {binary} but failed: {exc}")
    text = result.stdout + result.stderr
    match = re.search(r"\d+\.\d+\.\d+", text)
    detail = f"ollama {match.group(0)}" if match else binary
    if "could not connect" in text.lower():
        detail += " (server not running; only needed from Phase 7)"
    return CheckResult("ollama binary", Status.PASS, detail)


# ---------------------------------------------------------------------------
# GPU checks
# ---------------------------------------------------------------------------


def check_cuda() -> list[CheckResult]:
    try:
        import torch
    except ImportError as exc:
        return [CheckResult("torch CUDA available", Status.FAIL, f"torch not importable: {exc}")]

    available = torch.cuda.is_available()
    results = [
        CheckResult(
            "torch CUDA available",
            Status.PASS if available else Status.FAIL,
            f"torch {torch.__version__}, CUDA build {torch.version.cuda}",
        )
    ]
    if not available:
        return results
    props = torch.cuda.get_device_properties(0)
    results.append(
        CheckResult(
            "GPU visible to torch",
            Status.PASS,
            f"{props.name}, {props.total_memory / 1024**3:.1f} GB VRAM",
        )
    )
    bf16 = torch.cuda.is_bf16_supported()
    results.append(
        CheckResult(
            "bf16 support",
            Status.PASS if bf16 else Status.FAIL,
            "supported" if bf16 else "not supported",
        )
    )
    return results


def check_bitsandbytes() -> CheckResult:
    try:
        import bitsandbytes
    except (
        Exception
    ) as exc:  # bitsandbytes raises varied errors when its CUDA library fails to load
        return CheckResult("bitsandbytes import", Status.FAIL, f"{type(exc).__name__}: {exc}")
    return CheckResult("bitsandbytes import", Status.PASS, f"version {bitsandbytes.__version__}")


def check_unsloth_import() -> CheckResult:
    """Import Unsloth in a separate process: it patches transformers globally when imported."""
    code = "import unsloth, sys; sys.stdout.write('UNSLOTH_VERSION=' + unsloth.__version__)"
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired:
        return CheckResult("unsloth import", Status.FAIL, "timed out after 600 s")
    marker = "UNSLOTH_VERSION="
    if result.returncode == 0 and marker in result.stdout:
        version = result.stdout.split(marker, 1)[1].strip()
        return CheckResult("unsloth import", Status.PASS, f"version {version}")
    tail = (result.stderr or result.stdout).strip().splitlines()[-1:] or ["no output"]
    return CheckResult("unsloth import", Status.FAIL, f"exit {result.returncode}: {tail[0]}")


def check_tiny_model(
    model_id: str, revision: str | None, max_params_millions: int
) -> list[CheckResult]:
    """Load a tiny instruct model in 4-bit, attach LoRA, and run one forward and backward pass."""
    load_name = "4-bit load of tiny model"
    lora_name = "LoRA forward + backward"
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        reason = f"import failed: {exc}"
        return [
            CheckResult(load_name, Status.FAIL, reason),
            CheckResult(lora_name, Status.FAIL, "skipped"),
        ]

    if not torch.cuda.is_available():
        return [
            CheckResult(load_name, Status.FAIL, "CUDA not available"),
            CheckResult(lora_name, Status.FAIL, "skipped"),
        ]

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=revision, trust_remote_code=False
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            quantization_config=quant,
            dtype=compute_dtype,
            device_map={"": 0},
            trust_remote_code=False,
            use_safetensors=True,
        )
    except Exception as exc:  # surface any loader failure as a FAIL row instead of a traceback
        log.debug("Tiny model load failed", exc_info=True)
        return [
            CheckResult(load_name, Status.FAIL, f"{type(exc).__name__}: {exc}"),
            CheckResult(lora_name, Status.FAIL, "skipped"),
        ]

    n_params = sum(p.numel() for p in model.parameters())
    quantized = getattr(model, "is_loaded_in_4bit", False)
    load_ok = quantized and n_params <= max_params_millions * 1_000_000 * 1.05
    gpu_mb = torch.cuda.memory_allocated() / 1024**2
    results = [
        CheckResult(
            load_name,
            Status.PASS if load_ok else Status.FAIL,
            f"{model_id}, {n_params / 1e6:.0f}M stored params (4-bit packed), "
            f"4-bit={quantized}, {gpu_mb:.0f} MB on GPU",
        )
    ]

    try:
        lora = LoraConfig(
            r=8,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(model, lora)
        peft_model.train()
        batch = tokenizer(
            ["BRX-1 environment check: one tiny training step."], return_tensors="pt"
        ).to(0)
        output = peft_model(**batch, labels=batch["input_ids"])
        loss = output.loss
        loss.backward()
        grads = [
            p.grad
            for name, p in peft_model.named_parameters()
            if p.requires_grad and "lora_" in name
        ]
        grads_ok = bool(grads) and all(g is not None and torch.isfinite(g).all() for g in grads)
        loss_ok = bool(torch.isfinite(loss).item())
        results.append(
            CheckResult(
                lora_name,
                Status.PASS if grads_ok and loss_ok else Status.FAIL,
                f"loss {loss.item():.3f}, {len(grads)} LoRA tensors with finite gradients",
            )
        )
    except Exception as exc:  # report the failing step instead of crashing the whole check
        log.debug("LoRA step failed", exc_info=True)
        results.append(CheckResult(lora_name, Status.FAIL, f"{type(exc).__name__}: {exc}"))
    finally:
        del model
        torch.cuda.empty_cache()
    return results


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_checks(cfg: BaseConfig, *, include_gpu: bool = True) -> list[CheckResult]:
    steps: list[Callable[[], CheckResult | list[CheckResult]]] = [
        lambda: check_python(cfg.env_check.python_version),
    ]
    if include_gpu:
        steps += [
            check_cuda,
            check_bitsandbytes,
            check_unsloth_import,
            lambda: check_tiny_model(
                cfg.smoke_model.id, cfg.smoke_model.revision, cfg.smoke_model.max_params_millions
            ),
        ]
    steps += [
        lambda: check_disk(paths.ROOT, cfg.env_check.min_disk_gb),
        lambda: check_env_file(paths.ENV_FILE, cfg.env_check.required_env_keys),
        check_ollama,
    ]
    results: list[CheckResult] = []
    for step in steps:
        outcome = step()
        batch = outcome if isinstance(outcome, list) else [outcome]
        for item in batch:
            log.debug("%s: %s (%s)", item.name, item.status, item.detail)
        results.extend(batch)
    return results


def results_table(results: list[CheckResult]) -> Table:
    table = Table(title="brx env check", show_lines=False)
    table.add_column("Check", style="bold")
    table.add_column("Result")
    table.add_column("Detail", overflow="fold")
    for item in results:
        table.add_row(item.name, f"[{_STYLES[item.status]}]{item.status}[/]", item.detail)
    return table


def overall_ok(results: list[CheckResult]) -> bool:
    return all(item.status is not Status.FAIL for item in results)
