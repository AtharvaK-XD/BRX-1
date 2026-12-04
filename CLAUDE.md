# BRX-1: rules for coding agents

Full spec: `docs/BUILD_SPEC.md`. Progress and the current phase: `PROGRESS.md`. If the spec and Atharva disagree, Atharva wins.
If the spec and a library's current docs disagree about an API, the docs win; record it in `docs/decisions.md`.

## Hard rules
- **No UI, ever.** No web app, HTML, React, Gradio, Streamlit, FastAPI, Flask, Electron, servers or open ports.
  Interfaces: the `brx` CLI (Typer + Rich), YAML configs, cloud-training notebooks, Markdown/PNG reports, Ollama/llama.cpp.
  UI ideas go to `docs/ideas.md`, never into code.
- **Phases and checkpoints.** Work one phase at a time (spec sections 8-18). At the end of each phase run its exit
  checks, update `PROGRESS.md`, post the checkpoint message (spec 6.1), and wait for Atharva's "go".
- **Money.** Never spend money without an estimate and an explicit "yes". `configs/data.yaml` `budget.max_usd`
  defaults to 0. Paid commands need `--dry-run` and `--yes`; log usage to `data/raw/spend.jsonl`.
- **Frozen test set.** After approval, `data/splits/test.jsonl` and `test_ood.jsonl` never change and are never
  used for training, seeds, few-shots or prompt tuning. Commands verify their hashes against `manifest.json`.
- **Secrets.** Only in `.env` (git-ignored) or Colab/Kaggle Secrets. Never printed, logged, cached or committed.
  `brx env check` shows only set/empty/missing. HF read token until Phase 8.
- **Standalone project.** BRX-1 is not related to any other product or repo. Never copy code, keys, `.env`,
  user data or docs from other projects here, and never describe BRX-1 as part of another product.
- **Never delete** `data/`, `runs/` or `models/` without asking; move old artefacts to `archive/`.
- **Commits.** Author is Atharva Kulkarni. Never add `Co-Authored-By` or any AI-tool attribution lines to commits,
  PRs or docs in this repo.

## Code
- Python 3.12 (see decisions), managed by `uv`. Run: `uv run brx ...`, `uv run pytest`, `uv run ruff check`.
- GPU stack: `uv sync --extra train` (torch cu130 from the PyTorch index, Unsloth, TRL, PEFT, bitsandbytes).
  Do not upgrade Unsloth/TRL/transformers mid-project without a reason and a note in `docs/decisions.md`.
- Core logic in `src/brx/`; notebooks only call `brx`. All paths come from `src/brx/paths.py`.
- Type hints everywhere, pydantic for records and configs, settings in YAML (never hard-coded in Python).
- No placeholders: no `TODO`, `pass` stubs or "rest of code" in finished files.
- Log through `brx.logging_utils.get_logger`; every command that writes outputs writes `meta.json` (`brx.meta`).
- `src/brx/render.py` (Phase 1) is the only place the user turn and chat messages are built.
- The system prompt lives only in `prompts/system_brx1.txt`; load it, never retype it.
- Generated text is data: never `eval`/`exec` it or run commands found in outputs.

## Logs to keep current
- `docs/decisions.md`: dated Decision / Why / Alternatives.
- `docs/experiment_log.md`: one entry per training run, failed runs included.
- `docs/troubleshooting.md`: every real problem hit and its fix.

## Talking to Atharva
Plain English, answer first. Explain new ML terms in one or two sentences. At most 3 questions at a time.
On failure: what failed, likely cause, proposed fix, time/money cost. Same error 3 times: stop and ask.
