# BRX-1 progress

**Current phase:** Phase 2 (synthetic data generation). The pipeline is built and tested; the 50-example pilot
is running on the local teacher. Next: Atharva reviews 5 random pilot results and the rejection rate before
the full run (spec 11.3).

## Phases

- [x] Phase 0: Environment and project skeleton (spec section 8)
- [x] Phase 1: Confirm the contract, configs and seed data (section 9)
- [ ] Phase 2: Synthetic data generation (section 11): pipeline built, pilot in progress
- [ ] Phase 3: Clean, deduplicate, review and split (section 12)
- [ ] Phase 4: Base model, evaluation harness and baseline (section 13)
- [ ] Phase 5: Training BRX-1 with QLoRA (section 14)
- [ ] Phase 6: Evaluate and improve (section 15)
- [ ] Phase 7: Merge, export to GGUF, run in Ollama (section 16)
- [ ] Phase 8: Publish, private first (section 17)
- [ ] Phase 9 (optional): Scale up (section 18)

## Phase 1 exit checks (spec 9.6)

- [x] `schemas/archetypes.yaml` approved by Atharva (kept as written when he started Phase 2, 2026-12-04)
- [x] `configs/stack_versions.yaml` filled from registries and approved (same date)
- [x] 15 seeds reviewed by Atharva: approved as they are, all `accepted` (2026-12-04)
- [x] Probe files created: 50 probes (15 security_defensive, 15 injection, 10 out_of_scope, 10 harmful)
- [x] `pytest` passes, including 57 validator tests and 20 render tests (162 tests in total)
- [x] Checkpoint message posted

## Phase 2 exit checks (spec 11.8)

- [x] Licences and terms answered and recorded (teacher Qwen3.5-9B Apache-2.0, dataset private,
      base model Apache-2.0/MIT with no naming rule)
- [ ] Pilot of 50 reviewed and approved by Atharva
- [ ] About 1,800 candidates generated (or fewer, with the reason)
- [ ] Rejection reasons summarised: validator, critique, repair failed, parse failed
- [ ] `brx data stats` shows every taxonomy minimum met, or lists the gaps
- [ ] Total spend reported (local teacher: ₹0)
- [ ] Checkpoint message posted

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
cleaning, review and split tools (Phase 3),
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
2. Phase 2 pilot: review 5 random results and the rejection rate, then approve the full run (or ask for
   prompt changes).
