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
