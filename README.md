# BRX-1

BRX-1 is a small open-weight language model, fine-tuned with QLoRA, that turns a rough software idea into a
structured, XML-tagged prompt a coding AI can follow (in the style of Bedrock). This repository is the whole
pipeline: dataset → evaluation → fine-tune → GGUF export → Ollama.

It is a command-line and notebook project only. There is no web app, UI or server.

> Status: **Phase 0** (environment and skeleton). Results, a demo and the full command list arrive as later
> phases finish. See [PROGRESS.md](PROGRESS.md).

## Setup (Windows, NVIDIA GPU)

Requirements: an NVIDIA GPU with a recent driver (CUDA 13.0+ capable), [uv](https://docs.astral.sh/uv/),
git, at least 40 GB free disk. Ollama is optional until Phase 7.

```powershell
git clone https://github.com/AtharvaK-XD/BRX-1.git
cd BRX-1
uv sync --extra train            # Python 3.12 venv + PyTorch (cu130) + Unsloth + TRL + PEFT
Copy-Item .env.example .env      # then fill in values; never commit .env
uv run pre-commit install        # ruff + secret scanner + notebook output stripping
uv run brx env check             # GPU, 4-bit load, LoRA step, disk, .env, ollama
```

For CPU-only work (tests, linting) skip the GPU stack: `uv sync` then `uv run pytest` and `uv run ruff check`.

## Commands available so far

| Command | What it does |
|---|---|
| `uv run brx env check` | Phase 0 smoke tests: Python, CUDA, bf16, bitsandbytes, Unsloth import, 4-bit tiny-model load, LoRA forward/backward, disk, `.env` keys, ollama |
| `uv run brx env check --skip-gpu` | Same, without the GPU checks |

## Project docs

- [docs/BUILD_SPEC.md](docs/BUILD_SPEC.md): the full specification.
- [docs/decisions.md](docs/decisions.md): every decision with its reason.
- [docs/troubleshooting.md](docs/troubleshooting.md): problems hit and how they were fixed.

## Licence

Code: MIT (see [LICENSE](LICENSE)). Model weights will follow the base model's licence, recorded in Phase 4.
