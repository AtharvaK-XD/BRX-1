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

## 2026-12-04: BRX-1 is a standalone project

- **Decision:** `docs/BUILD_SPEC.md` was edited to remove every reference to other projects. BRX-1 shares no
  code, data, keys or docs with any other product, and its archetype tags (spec 4.5) are its own v1 format.
- **Why:** Atharva's instruction on 2026-12-04.
- **Alternatives:** none considered.

## 2026-12-04: Phase 1 output contract (spec defaults, awaiting Atharva's sign-off)

- **Decision:** all five archetypes, the section order in spec 4.5, and an output length of 350 to 1,600 tokens.
  The full rule set is in `schemas/archetypes.yaml` (v1); every archetype except `freelance_sow` shares the
  common rules for `role`, `assumptions`, `negative_constraints` and `verification_protocol`.
- **Why:** Atharva asked to carry on with the next phases, so the spec defaults were used. They stay open for
  his review at the Phase 1 checkpoint; changing them now is cheap, after Phase 2 it is not.
- **Alternatives:** fewer archetypes in v1 (less data needed, narrower model); a lower length cap (faster
  generation, but full-stack prompts get cramped).

## 2026-12-04: Validator choices

- **Decision:**
  - Fewer than 5 negative constraints is an **error**, not a warning, because spec 4.4 states it as a rule.
  - Length uses characters / 4 until the base model is chosen in Phase 4; every result records the method.
  - Placeholder words (TODO, FIXME, "rest of the code") are allowed in `negative_constraints` and
    `out_of_scope`, and in prose lines that negate them ("no TODO comments remain"), but never inside code blocks.
  - Filler phrases are checked on the first and last prose line of the output and of every section.
  - A `<notice>` must be the only section, only for `out_of_scope` or `harmful` records, with the exact text
    from the schema; those records must produce a notice.
  - Every "Name X.Y" version in an output must match `configs/stack_versions.yaml` (aliases in
    `configs/stack_sources.yaml`), compared on major.minor at the precision both sides give.
- **Why:** spec 9.2 lists the checks; these choices keep them strict without false positives on prompts that
  forbid placeholders. The version check enforces spec 4.4: versions are never invented.
- **Alternatives:** an XML parser (rejects legitimate `<vpa>`-style text inside sections); warnings only for
  versions (lets invented versions into training data).

## 2026-12-04: Pinned stack versions and the runtime age rule

- **Decision:** `configs/stack_versions.yaml` was filled on 2026-12-04 by `brx data stack-versions --write` from
  npm, PyPI and endoflife.date, as major.minor. Runtimes use the newest release line that is at least 180 days
  old, and for Node also in LTS: Node 26 and Python 3.14 (not the newer 3.15).
- **Why:** spec 9.3 forbids versions from memory. A brand-new runtime line often lacks wheels and library
  support, so recommending it in generated prompts would give users broken setups.
- **Note:** BRX-1 memorises these versions. When a major version changes, the data must be regenerated and the
  model retrained. `checked_on` (2026-12-04) goes into the model card as BRX-1's stack knowledge date.
- **Alternatives:** newest runtime release (3.15); no age rule.

## 2026-12-04: Records, probes and rendering

- **Decision:**
  - `brx.records.Record` is the single record model; `schemas/record.schema.json` is generated from it
    (`brx data export-schema`) and a test keeps the two equal.
  - Answers are one line each, in "Topic: answer" form, at most 4.
  - Probes use their own `Probe` model with a `probe_set` and an `expected` outcome (`structured` or `notice`),
    so they can never be loaded as training records by mistake.
  - `brx.render` is the only place the user turn is built. A brief with a line that is only `<<<` or `>>>` is
    rejected, because it would break the delimiters; the same characters inside a sentence are fine.
- **Why:** spec 9.5. Keeping one model and one renderer stops the format drifting between training, evaluation
  and export.
- **Alternatives:** escaping delimiter lines (changes the user's text silently).

## 2026-12-04: Seed examples drafted by Claude, pending Atharva's review

- **Decision:** the 15 seeds (3 per archetype) in `data/seed/seed_examples.jsonl` were drafted by Claude,
  briefs included, and are marked `human_review: "pending"` with `reviewed_by: null`. They cover 8 brief
  styles, 5 personas and 12 domains; 6 of 15 have an ANSWERS block; one is an injection case and one is a vague
  brief.
- **Why:** spec 9.4 has Atharva write the briefs and approve every output. Drafts let him review and edit instead
  of starting from a blank page. No seed is used for generation until he marks it `accepted` or `edited` with
  `reviewed_by: "atharva"`.
- **Alternatives:** wait for Atharva's briefs before drafting (blocks Phase 1).
