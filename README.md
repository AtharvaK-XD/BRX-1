# BRX-1

BRX-1 is a small open-weight language model, fine-tuned with QLoRA, that turns a rough software idea into a
structured, XML-tagged prompt a coding AI can follow. This repository is the whole
pipeline: dataset → evaluation → fine-tune → GGUF export → Ollama.

It is a command-line and notebook project only. There is no web app, UI or server.

> Status: **Phase 1** (output contract, pinned versions, seeds and probes) is built and awaiting review.
> Results, a demo and the full command list arrive as later phases finish. See [PROGRESS.md](PROGRESS.md).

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
| `uv run brx data stack-versions [--write]` | Look up current library and runtime versions on npm, PyPI and endoflife.date; `--write` updates `configs/stack_versions.yaml` |
| `uv run brx data validate FILE.jsonl [--seeds]` | Check every record: schema, user turn, output format, length and pinned versions |
| `uv run brx data show FILE.jsonl --id ID` | Print one record as the model sees it (user turn, then expected output) |
| `uv run brx data probes` | Check the four probe files in `data/probes/` (never used for training) |
| `uv run brx data export-schema` | Regenerate `schemas/record.schema.json` from the record model |
| `uv run brx data teacher-check` | Check the teacher endpoint and model with one tiny call: speed, and that thinking is off |
| `uv run brx data gen-briefs --n 1800 [--limit N] [--dry-run] [--yes]` | Write realistic briefs (and ANSWERS blocks) for the taxonomy plan to `data/raw/briefs.jsonl` |
| `uv run brx data gen-special [--dry-run] [--yes]` | Add the injection, out-of-scope, harmful and vague briefs |
| `uv run brx data gen-outputs [--limit N] [--dry-run] [--yes]` | Teacher output for each pending brief, validated, with one repair request if it fails |
| `uv run brx data critique [--limit N] [--dry-run] [--yes]` | Score each output; keep the good ones in `data/interim/candidates.jsonl` |
| `uv run brx data stats [FILE]` | Counts per taxonomy axis, minimum-count gaps, rejection reasons and critique scores |
| `uv run brx data sample FILE -n 5 [--seed S]` | Show random records as the model sees them |

Generation is resumable: rerun the same command and it continues where it stopped. Every request is cached in
`data/raw/cache/`. `--dry-run` shows calls, tokens, cost, time and 3 sample prompts without calling the teacher.
The default teacher is local (Ollama, ₹0). Create its alias once with
`ollama create brx-teacher-qwen3.5-9b -f ollama/teacher.Modelfile`.

## Output format

Every output is a fixed sequence of XML-style sections for one of five archetypes (`coding_agent`,
`full_stack`, `cli_tool`, `hackathon_mvp`, `freelance_sow`). The full contract is in
[schemas/archetypes.yaml](schemas/archetypes.yaml), and `data/seed/seed_examples.jsonl` has three worked
examples per archetype.

## Project docs

- [docs/BUILD_SPEC.md](docs/BUILD_SPEC.md): the full specification.
- [docs/decisions.md](docs/decisions.md): every decision with its reason.
- [docs/troubleshooting.md](docs/troubleshooting.md): problems hit and how they were fixed.

## Licence

Code: MIT (see [LICENSE](LICENSE)). Model weights will follow the base model's licence, recorded in Phase 4.
