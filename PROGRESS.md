# BRX-1 progress

**Current phase:** Phase 1 (contract, configs and seed data) is built and its automatic checks pass.
Waiting for Atharva to review the contract, the stack versions and the 15 seeds, and to answer the Phase 2
questions below, before Phase 2 starts.

## Phases

- [x] Phase 0: Environment and project skeleton (spec section 8)
- [ ] Phase 1: Confirm the contract, configs and seed data (section 9): built, awaiting Atharva's review
- [ ] Phase 2: Synthetic data generation (section 11)
- [ ] Phase 3: Clean, deduplicate, review and split (section 12)
- [ ] Phase 4: Base model, evaluation harness and baseline (section 13)
- [ ] Phase 5: Training BRX-1 with QLoRA (section 14)
- [ ] Phase 6: Evaluate and improve (section 15)
- [ ] Phase 7: Merge, export to GGUF, run in Ollama (section 16)
- [ ] Phase 8: Publish, private first (section 17)
- [ ] Phase 9 (optional): Scale up (section 18)

## Phase 1 exit checks (spec 9.6)

- [ ] `schemas/archetypes.yaml` approved by Atharva (spec defaults in place)
- [ ] `configs/stack_versions.yaml` filled from registries (done, 2026-12-04) and approved by Atharva
- [ ] 15 seeds reviewed by Atharva (15 drafted, all pass the validator, all `pending`)
- [x] Probe files created: 50 probes (15 security_defensive, 15 injection, 10 out_of_scope, 10 harmful)
- [x] `pytest` passes, including 57 validator tests and 20 render tests (162 tests in total)
- [x] Checkpoint message posted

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

Modules and configs that need later-phase decisions are written in their phase rather than as empty stubs:
providers, taxonomy, data generation and teacher prompts (Phase 2), cleaning, review and split tools (Phase 3),
`configs/eval.yaml`, the eval harness and judge prompt (Phase 4), training configs, trainers and
`notebooks/train_cloud.ipynb` (Phase 5), export (Phase 7), publish (Phase 8).

## Last checkpoint

```
PHASE 1 BUILT: Contract, configs and seed data (2026-12-04), awaiting review
What I did:
- Output contract in schemas/archetypes.yaml (v1): 5 archetypes, section order from spec 4.5,
  350-1,600 tokens, per-section rules, filler and placeholder lists, exact <notice> texts.
- Validator (src/brx/data/validate.py) covering every check in spec 9.2, plus a check that each
  "Name X.Y" version in an output matches configs/stack_versions.yaml.
- Stack versions filled from npm, PyPI and endoflife.date (checked 2026-12-04).
- Record and probe models, generated JSON schema, and render.py (the only place the user turn is built).
- 15 seed drafts (3 per archetype) and 50 probes.
- New commands: brx data validate, brx data probes, brx data show, brx data export-schema.
Files created or changed: schemas/{archetypes.yaml,record.schema.json}, configs/{stack_sources,
  stack_versions,data}.yaml, src/brx/{archetypes,records,render,cli,config}.py,
  src/brx/data/{validate,stack_versions,checks}.py, data/seed/seed_examples.jsonl, data/probes/*.jsonl,
  tests/{test_validate,test_render,test_records,test_stack_versions,test_seeds_and_probes,test_cli}.py,
  docs/decisions.md, PROGRESS.md, README.md
How to check it yourself:
  uv run brx data validate data/seed/seed_examples.jsonl --seeds
  uv run brx data show data/seed/seed_examples.jsonl --id seed-001
  uv run brx data probes
  uv run pytest
Numbers: 15/15 seeds pass (548-1,053 tokens by chars/4); 50/50 probes in place; 162 tests pass; ruff clean.
Problems or risks: the seed briefs were drafted by Claude, not written by Atharva as spec 9.4 asks, so
  they need his edits for a truly human voice. Token counts are chars/4 until the base model is chosen.
Money spent: ₹0 / $0
Next phase: Phase 2, synthetic data generation. Needs the answers below first.
```

## Open questions for Atharva

1. Code licence: MIT by default. Keep MIT, or prefer Apache-2.0?
2. Phase 1 review: approve the contract (`schemas/archetypes.yaml`), the versions
   (`configs/stack_versions.yaml`) and each seed (edit freely; mark `accepted` or `edited` with
   `reviewed_by: "atharva"`).
3. Phase 2 (spec 11.1): which teacher model (default: a permissively licensed open-weight model run locally in
   Ollama, ₹0), which base model family to plan for (its licence may add naming rules), and whether the dataset
   will be public, private or unpublished (default: private, publish only the data card).
