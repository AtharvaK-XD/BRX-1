# BRX-1 progress

**Current phase:** Phase 0 (environment and skeleton). Waiting for Atharva's "go" to start Phase 1.

## Phases

- [x] Phase 0: Environment and project skeleton (spec section 8)
- [ ] Phase 1: Confirm the contract, configs and seed data (section 9)
- [ ] Phase 2: Synthetic data generation (section 11)
- [ ] Phase 3: Clean, deduplicate, review and split (section 12)
- [ ] Phase 4: Base model, evaluation harness and baseline (section 13)
- [ ] Phase 5: Training BRX-1 with QLoRA (section 14)
- [ ] Phase 6: Evaluate and improve (section 15)
- [ ] Phase 7: Merge, export to GGUF, run in Ollama (section 16)
- [ ] Phase 8: Publish, private first (section 17)
- [ ] Phase 9 (optional): Scale up (section 18)

## Definition of done (spec section 5)

- [x] 1. `brx env check` passes on Atharva's machine (2026-12-04, 11/11 PASS)
- [ ] 2. >= 1,000 clean training examples and a frozen test set of >= 120
- [ ] 3. Baseline evaluation report for the untouched base model in `reports/`
- [ ] 4. Adapter and merged model with config and data hashes saved next to them
- [ ] 5. Target metrics met on the frozen test set (or honestly explained)
- [ ] 6. GGUF `q4_k_m` runs in Ollama; speed and memory recorded; format validity within 3 points
- [ ] 7. Hugging Face repo `brx-1` created private with a complete model card
- [ ] 8. GitHub README with setup steps, results table and reproducible command list
- [ ] 9. `pytest` passes and `ruff check` reports no errors
- [ ] 10. A fresh clone can rerun evaluation on the published model

## Files that arrive in later phases

The skeleton creates every folder in spec section 7. Modules and configs that need later-phase decisions are written
in their phase rather than as empty stubs: `records.py` and `render.py` (Phase 1), `schemas/*`,
`configs/stack_versions.yaml`, seeds and probes (Phase 1), providers, data generation and teacher prompts
(Phase 2), cleaning, review and split tools (Phase 3), `configs/eval.yaml`, the eval harness and judge prompt
(Phase 4), training configs, trainers and `notebooks/train_cloud.ipynb` (Phase 5), export (Phase 7), publish (Phase 8).

## Last checkpoint

```
PHASE 0 DONE: Environment and project skeleton (2026-12-04)
What I did:
- Detected the machine: Windows 11 (no WSL2), RTX 4050 6 GB, driver 621.40 (CUDA <= 13.5), 15.7 GB RAM, 224 GB free.
- Native Windows runtime (Atharva's choice); uv project on Python 3.12 with PyTorch 2.14.1+cu130,
  Unsloth 2026.12.1, transformers 5.17.0, TRL 1.15.0, PEFT 0.22.0, bitsandbytes 0.50.2, all locked in uv.lock.
- Fixed a uv resolution trap that silently picked a 2025 Unsloth (override for Unsloth's triton marker).
- Built the skeleton: paths, config, logging, meta.json writer, `brx` CLI and `brx env check`; continuity docs.
- Pre-commit hooks: ruff check/format, detect-secrets (empty baseline), nbstripout.
Files created or changed: pyproject.toml, uv.lock, src/brx/*, tests/*, configs/base.yaml, configs/data.yaml,
  prompts/system_brx1.txt, ollama/Modelfile.template, CLAUDE.md, PROGRESS.md, README.md, LICENSE,
  docs/{BUILD_SPEC,decisions,experiment_log,troubleshooting,ideas}.md, .gitignore, .gitattributes,
  .env.example, .pre-commit-config.yaml, .secrets.baseline
How to check it yourself:
  uv run brx env check
  uv run pytest
  uv run ruff check
Numbers: env check 11/11 PASS (4-bit SmolLM2-135M load uses ~107 MB VRAM; LoRA step gives finite grads
  on 120 LoRA tensors); 33 unit tests pass; ruff clean.
Problems or risks: native Windows is less battle-tested than Linux for bitsandbytes/Triton, though the
  smoke tests pass. About 2.5 GB of the 6 GB VRAM is used by desktop apps when idle; close them before
  training. Only 2.3 GB RAM was free at detection time.
Money spent: ₹0 / $0
Next phase: Phase 1, confirm the contract, configs and seed data. Say "go" to continue.
```

## Open questions for Atharva

1. Code licence: MIT by default. Keep MIT, or prefer Apache-2.0?
2. Phase 1: do the archetype tag names and order in spec 4.5 match Bedrock's real templates? If not, a path to
   the template file (only the templates will be read) or the pasted tags.
3. Phase 1: include all five archetypes in v1, and is 350-1,600 output tokens the right length?
