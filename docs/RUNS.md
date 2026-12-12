# Run log

Newest first. One entry per Kaggle run. Copy the template.

## Template

### run-NNN - YYYY-MM-DD - short title
- Hypothesis: what this run is meant to show
- Change vs previous run: exactly ONE thing (config key, data, code)
- Commit: <git sha>
- Kernel: mugishaalainpaisible/sabyinyo-finetune-v1 (status: COMPLETE / ERROR)
- Data: file, rows, rules hash (python tools/build_rules.py build prints it)
- Result: final loss (finite?), eval numbers vs gates in rules/rules.yaml
- Decision: promote / retry with <next single change> / abandon

## Owner decisions recorded

- 2026-12-06: Opus outputs are NOT used as training data (ROADMAP). Data v1 uses MBPP (CC-BY-4.0), MultiPL-E (MIT) and Qwen2.5-Coder-7B-Instruct generations (Apache-2.0) kept only if they pass hidden tests.
- 2026-12-06: owner asked for Phases 1-5 to be run end to end. Phase 5 base: Qwen2.5-Coder-7B (Apache-2.0, 4-bit QLoRA) instead of the 3B (Qwen research license, non-commercial). Owner can veto.
- Jobs now run on Kaggle T4 x2 (P100 retired) through `tools/kaggle_job.sh`, from the local tree uploaded as the private dataset `mugishaalainpaisible/sabyinyo-code`. They push nothing to HF.

### job-002 - 2026-12-12 - Phase 1+2 (dev baseline done; failed later)
- Hypothesis: measure the untouched base on the task suite; generate Data v1.
- Change vs previous run: new job kernel `sabyinyo-job` (T4 x2), eval suite eval/tasks (481 tasks).
- Commit: 864b560 (local branch claude/roadmap-p1-p5)
- Kernel: mugishaalainpaisible/sabyinyo-job v1 (status: ERROR)
- Result: dev baseline complete (results/phase1/baseline_dev.json). Test-split sampling: both generation workers killed (exit -9, host memory) after slowing to 2.5x the dev pace.
- Decision: retry with one change: generation runs in fresh worker processes per 64-prompt chunk, frees CUDA cache per batch, logs peak RSS (job-003).

Baseline, Qwen2.5-Coder-1.5B untouched, dev split (n=5, T=0.8):

| lang | tasks | pass@1 greedy | pass@1 sampled | pass@5 | best-of-5 (visible examples) | py parse | hard viol. (greedy) |
|---|---|---|---|---|---|---|---|
| python | 82 | 0.524 | 0.488 | 0.829 | 0.585 | 0.976 | 2 |
| typescript | 79 | 0.506 | 0.375 | 0.734 | 0.671 | - | 0 |
| bash | 79 | 0.317 | 0.241 | 0.519 | 0.443 | - | 0 |
| all | 240 | 0.450 | 0.369 | 0.696 | 0.567 | 0.976 | 2 |

Gates on the base model: hard violations 2 (gate 0: FAIL, both are Python outputs that do not parse), parse rate 0.976 (gate 0.95: pass).

### run-024 - 2026-08-30 - fp32 diagnostic (Phase 0 exit)
- Hypothesis: loss=nan on P100 comes from fp16 numerics; in fp32 the loss stays finite.
- Change vs previous run: precision fp16 -> fp32
- Commit: 9925192
- Kernel: mugishaalainpaisible/sabyinyo-finetune-v1 (status: COMPLETE)
- Data: data/processed/sft.jsonl, 5 rows, rules hash 54091c6f17a4
- Result: 2000/2000 steps, loss finite throughout (memorised the 5 rows by step ~240). Checkpoints pushed to map-boy/sabyinyo-codegen. CPU spot check of step_2000 on 10 unseen prompts: 0 hard violations, Python parse 8/8.
- Decision: Phase 0 done.
