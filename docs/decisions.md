# Decisions

Dated entries: Decision / Why / Alternatives considered. Newest at the bottom.

## 2026-12-04: Runtime is native Windows, not WSL2

- **Decision:** train and run everything natively on Windows 11 Home (build 26300).
- **Why:** Atharva chose native Windows. WSL2 is not installed; installing it needs admin rights and a reboot.
  Current Unsloth releases publish an official Windows install path, and `triton-windows` and Windows
  `bitsandbytes` wheels exist. Per spec 8.2, fall back to WSL2 on the first hard install failure.
- **Alternatives:** WSL2 + Ubuntu (better-tested for bitsandbytes/Triton; costs a reboot and a second OS);
  cloud notebooks only (no local training).

## 2026-12-04: Machine as detected in Phase 0

- OS: Windows 11 Home Single Language 10.0.26300. WSL: not installed.
- GPU: NVIDIA GeForce RTX 4050 Laptop GPU, 6141 MiB VRAM, driver 621.40 (supports CUDA up to 13.5).
  About 2.5 GB of VRAM is used by desktop apps (browsers, overlays) when idle; close them before training.
- RAM: 15.7 GB total. Disk: about 224 GB free on C:.
- Tools: git 2.54, uv 0.12.9, Ollama 0.40.16 (installed, not running), GitHub CLI installed.

## 2026-12-04: Python 3.12 instead of the spec's 3.11

- **Decision:** the project venv uses CPython 3.12 (`requires-python = ">=3.12,<3.13"`).
- **Why:** Unsloth's official Windows instructions use Python 3.12 (Conda path) or 3.13 (uv path); 3.11 is not
  their documented Windows version. 3.12 was already installed by uv, has wheels for every dependency
  (torch, bitsandbytes, triton-windows, lxml, datasketch), and is supported by Unsloth (`>=3.9,<3.15`).
- **Alternatives:** 3.11 (spec default; no advantage on Windows); 3.13 (newest Unsloth-documented version, but
  a smaller wheel ecosystem for the rest of the stack).

## 2026-12-04: PyTorch cu130 build, managed by uv with a lock file

- **Decision:** `torch` and `torchvision` come from the PyTorch `cu130` index
  (`https://download.pytorch.org/whl/cu130`), declared as an explicit uv index in `pyproject.toml`.
  The GPU stack is the `train` extra: `uv sync --extra train`.
- **Why:** on Windows, plain `pip install torch` from PyPI gives a CPU-only build. Unsloth's Windows docs use the
  cu130 index and the driver supports CUDA 13.5, so cu130 is supported with room to spare. Using a uv project
  (instead of `uv pip install unsloth --torch-backend=auto`) gives a reproducible `uv.lock`, as spec 8.3 requires.
  The extra keeps CPU-only installs (tests, CI) light.
- **Alternatives:** cu132 (newer, but Unsloth's package metadata only lists cu126/cu128/cu130 extras);
  `--torch-backend=auto` (convenient, but not lockable in a project).

## 2026-12-04: Locked training stack

Resolved by `uv lock` on 2026-12-04 and recorded in `uv.lock`. These must stay together; do not upgrade one
without the others and a new entry here.

| Package | Version |
|---|---|
| unsloth / unsloth-zoo | 2026.12.1 / 2026.12.1 |
| torch / torchvision | 2.14.1+cu130 / 0.29.1+cu130 |
| torchao | 0.18.0 |
| transformers | 5.17.0 |
| trl | 1.15.0 |
| peft | 0.22.0 |
| accelerate | 1.16.0 |
| bitsandbytes | 0.50.2 |
| datasets | 4.8.5 |
| triton-windows | 3.9.0.post30 |
| xformers | 0.0.36 |

Note: Unsloth caps transformers, TRL, datasets and huggingface_hub below their newest releases
(e.g. transformers 5.17 rather than 5.26). That is expected; Unsloth patches specific versions.

## 2026-12-04: uv override for Unsloth's triton marker

- **Decision:** `[tool.uv] override-dependencies = ["triton>=3.0.0; sys_platform == 'linux'"]` and the floor
  `unsloth>=2026.12.1`.
- **Why:** without them uv silently resolved Unsloth 2025.7.2 (see `docs/troubleshooting.md`). Unsloth declares
  triton with `'linux' in sys_platform`, a marker uv cannot evaluate, so it treated Linux-only triton as
  required on Windows. The override states the intended marker.
- **Alternatives:** `uv pip install` without a lock (loses reproducibility).

## 2026-12-04: Tiny smoke-test model

- **Decision:** `HuggingFaceTB/SmolLM2-135M-Instruct` for `brx env check` and `brx smoke`.
- **Why:** Apache-2.0, safetensors weights, no `trust_remote_code`, Llama-style module names
  (`q_proj`, `v_proj`), and about 135M parameters, well under the spec's 1B limit.
- **Alternatives:** Qwen3-0.6B (larger download), SmolLM2-360M-Instruct.

## 2026-12-04: Code licence MIT (default, pending Atharva's confirmation)

- **Decision:** the code is MIT-licensed (`LICENSE`). Model weights will follow the base model's licence (Phase 4).
- **Why:** spec 17.1 names MIT as the sensible default and the code licence is Atharva's choice.
- **Alternatives:** Apache-2.0 (adds an explicit patent grant).

## 2026-12-04: Pre-commit hooks run the locked tools

- **Decision:** `.pre-commit-config.yaml` uses `repo: local` hooks that call `uv run --no-sync` for ruff (check
  and format), detect-secrets (with `.secrets.baseline`) and nbstripout.
- **Why:** hook versions then come from `uv.lock` instead of a second, separately pinned set of tools.
- **Alternatives:** upstream hook repos (`astral-sh/ruff-pre-commit`, `Yelp/detect-secrets`), which pin their
  own versions; gitleaks (not installed on this machine).

## 2026-12-04: Existing GitHub repository and commit attribution

- **Decision:** the code lives in Atharva's existing GitHub repository `AtharvaK-XD/BRX-1`, branch `main`.
  Commits are authored by Atharva Kulkarni with no AI co-author trailers (Atharva's instruction).
- **Why:** the repo already existed with an initial commit; building on it keeps its history.
