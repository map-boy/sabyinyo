# Roadmap: from plumbing to a code-only specialist

Owner goal: a code-only model (no general chat) that generates code as well as possible, governed by Claude Opus.

## Honest target

Matching a frontier model across all coding is not realistic on a 1.5B base and a 16 GB P100. The target is a specialist that:
1. beats its own base model on the owner's task suite (Phase 1 sets the baseline),
2. passes the owner's rules (`rules/`) with zero hard violations,
3. gets better still with test-time verification (n candidates, run tests, keep a passing one),
4. escalates what it cannot do to Opus instead of guessing.

"Better than X" is only claimed against a held-out suite the model never trained on.

## Division of labour

| Opus (governor) | Small model (worker) |
|---|---|
| Writes and maintains rules, tests and the task suite | Generates code for the common tasks |
| Runs the loop in README section 5 and logs every run | Is trained and evaluated by the loop |
| Judges outputs, curates and verifies data | Gets sampled n times, filtered by tests |
| Takes tasks the router escalates | |

Decision for the owner (record the answer in docs/RUNS.md): do NOT use Opus-written outputs as training data until the current Anthropic terms on training other models are checked. Use own code, open-licensed datasets and execution-verified generations instead. Opus writing rules, tests and judging is separate from this.

## Phases (each has an exit gate; do not skip)

### Phase 0 - Plumbing works
- `python tools/build_rules.py filter` runs clean on `data/processed/sft.jsonl`.
- Check the last kernel status/log (`kaggle_output_watch/`), then one fp32 run with finite loss.
- Exit: a full run ends COMPLETE, loss finite, checkpoint on `map-boy/sabyinyo-codegen`.

### Phase 1 - Baseline and test suite
- Build `eval/tasks/`: 50-100 tasks in the owner's stacks, each with unit tests, stored outside the training data. Split into dev and a locked test set.
- Evaluate the untouched base model on it (pass@1, pass@5, rule violations).
- Exit: a baseline table in docs/RUNS.md. Without it nothing later counts as progress.

### Phase 2 - Data v1 (1k-3k samples)
- Sources: the owner's own repos, open datasets with licenses that allow it (record license per source), generated samples verified by running them. Use the prompt contract in docs/PROMPTING.md for every sample.
- Dedupe, remove anything overlapping the test set, run `tools/build_rules.py filter`.
- Exit: rejects reviewed, per-language counts balanced, license list recorded.

### Phase 3 - SFT v1
- One LoRA run on Data v1. Change nothing else.
- Exit: beats the Phase 1 baseline on the dev set and meets the gates in `rules/rules.yaml`; otherwise diagnose one hypothesis and retry.

### Phase 4 - Verification loop (the big lever)
- Sample n candidates per task, run tests, keep passers, retrain on them (rejection-sampling fine-tuning). Build preference pairs (passing vs failing) for `training/dpo.py`.
- Add test-time best-of-n with test execution to `inference/`.
- Exit: pass@1 with verification beats Phase 3 on the locked test set.

### Phase 5 - Scale the base
- Only after Phase 4 plateaus. Try a larger code base (3B-7B) and a GPU that makes the torch pin unnecessary: Kaggle T4 (sm_75) does not need the sm_60 workaround. Opus checks `kaggle kernels push --help` for how to pick the accelerator.
- Exit: same suite, same gates, compared against the smaller model.

### Phase 6 - Serve and route
- `inference/serve.py` behind an OpenAI-compatible endpoint. A router sends a task to Opus when the small model fails its own tests or the task is outside the stacks in `rules/stack/`.
- Exit: end-to-end demo, measured fraction of tasks handled without escalation.

### Phase 7 - Continuous governance
- Rule edited -> `build` -> regenerate/refilter data -> retrain -> eval -> log. Regressions on the locked suite block promotion.

## Stop conditions for the agent
Ask the owner before: changing base model, spending paid compute, changing gates, using any data whose license is unknown, or promoting weights.