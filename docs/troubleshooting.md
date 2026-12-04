# Troubleshooting

Every real problem hit in this project and its fix. The generic table is in `docs/BUILD_SPEC.md` section 23.

## 2026-12-04: uv resolved a year-old Unsloth (2025.7.2)

- **Symptom:** `uv lock` succeeded but picked `unsloth 2025.7.2` instead of the current release.
- **Cause:** Unsloth declares `triton` with the marker `'linux' in sys_platform`. uv cannot evaluate that form,
  so on Windows it believed Linux-only `triton` wheels were required and silently fell back to an old Unsloth
  that did not have the requirement. Pinning `unsloth>=2026.12.1` exposed the real error.
- **Fix:** in `pyproject.toml`, `[tool.uv] override-dependencies = ["triton>=3.0.0; sys_platform == 'linux'"]`
  plus the floor `unsloth>=2026.12.1`. Windows gets `triton-windows` through Unsloth's own Windows dependency.
- **Check:** `uv tree --package unsloth --depth 1` should show the current Unsloth version.

## 2026-12-04: Hugging Face "symlinks not supported" warning on Windows

- **Symptom:** the first model download prints a warning that the cache cannot use symlinks.
- **Cause:** Windows only allows symlinks with Developer Mode or an admin shell.
- **Effect:** harmless; the cache stores full copies, so it uses more disk when one model has several revisions.
- **Optional fix:** turn on Windows Developer Mode (Settings > System > For developers), or set
  `HF_HUB_DISABLE_SYMLINKS_WARNING=1` to hide the message.

## 2026-12-04: Harmless import warnings from torchao and torch

- `SyntaxWarning: invalid escape sequence '\.'` from `torchao/quantization/quant_api.py` and
  `register_constant() on Enum subclasses is deprecated` from torch are library-internal and do not affect
  results. Ignore them; they come from the locked versions in `uv.lock`.

## 2026-12-04: `teacher-check` said the teacher model was "not served"

- **Symptom:** `brx data teacher-check` reported `brx-teacher-qwen3.5-9b` missing although `ollama create`
  had succeeded.
- **Cause:** Ollama lists a model created without a tag as `brx-teacher-qwen3.5-9b:latest`, and the check
  compared names exactly.
- **Fix:** the check now treats `NAME` and `NAME:latest` as the same model.

## 2026-12-04: The first teacher call takes about 100 seconds

- **Symptom:** the first request after Ollama starts (or after the model has been idle) is very slow.
- **Cause:** Ollama loads the 6.5 GB model into memory on first use.
- **Fix:** none needed. `teacher.timeout_s` is 900 s so the first call does not time out. Run
  `brx data teacher-check` once before a long run to load the model.

## 2026-12-04: The 9B teacher does not fit in 6 GB of VRAM

- **Symptom:** `ollama ps` shows the teacher split about 46% CPU / 54% GPU, and generation is slow.
- **Cause:** Qwen3.5-9B at 4-bit plus a 12,288-token context needs about 6.5 GB; the RTX 4050 has 6 GB, so
  Ollama keeps some layers on the CPU.
- **Fix options:** accept the speed (₹0, runs in the background); a smaller teacher (lower quality); or a hosted
  provider (fast, costs money, needs an estimate and Atharva's "yes"). The measured speed is in
  `configs/data.yaml` under `teacher.local_speed`, which the dry-run time estimates use.

## 2026-12-04: Teacher briefs repeated the prompt's category wording

- **Symptom:** in the 2-brief smoke test, a run-on brief said "a few screens and commands" and "a small full
  product", which is the prompt's description of the cell rather than a user's idea.
- **Cause:** the spec 11.4 template gives the complexity and archetype descriptions but does not say not to
  copy them.
- **Fix:** added the rule "Pick one specific idea and say what it should do. Do not copy the wording of the
  description above." to `prompts/teacher_brief_v1.txt`. The smoke-test briefs were moved to
  `archive/pilot-smoke-2026-12-04/`. The next 4 briefs described specific ideas.

## 2026-12-04: The critique called real pinned versions "future-dated"

- **Symptom:** critique scores of 1 on `real_technologies` with problems like "Node.js 26, React 19.3,
  Next.js 16.5 are future-dated and do not exist yet", and complaints that an output did not use Prisma or
  Drizzle from the pinned list.
- **Cause:** the teacher's training data is older than `configs/stack_versions.yaml`, and the prompt showed the
  table without saying what it was for.
- **Fix:** the critique prompt now says the versions are already checked by code, are newer than the model's
  knowledge, and are allowed versions rather than a required stack. See the decision of the same date.

## 2026-12-04: Critique calls failed with HTTP 500 "token repeat limit reached"

- **Symptom:** `brx data critique` failed after 5 attempts with HTTP 500 from Ollama. Calling the endpoint
  directly showed `prediction aborted, token repeat limit reached`.
- **Cause:** the `qwen3.5` model in Ollama sets `presence_penalty 1.5` by default (`ollama show qwen3.5:9b
  --parameters`), so every request used it, not just briefs. In JSON mode the penalty pushed the model away
  from the tokens JSON needs until it looped on whitespace, and Ollama aborted the request. The penalty also
  distorted earlier scores by discouraging repeated digits.
- **Fix:** `teacher.extra_body.presence_penalty: 0.0` in `configs/data.yaml`; only the brief stage overrides
  it to 1.5. Check the sampler line in `%LOCALAPPDATA%\Ollama\server.log` (`presence_penalty = 0.000`).
