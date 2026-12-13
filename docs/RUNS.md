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

### job-007 - 2026-12-13 - Phase 4 verification loop (RFT data + best-of-n)
- Hypothesis: retraining on v1 + test-verified self-samples (rejection-sampling fine-tuning), plus test-time best-of-n, beats Phase 3 on the locked test set.
- Change vs Phase 3: data only (data/processed/sft_v2.jsonl, 4022 rows = Data v1 + 2804 verified SFT-v1 samples, deduped). Same recipe (configs/finetune_sft_v2.yaml).
- Kernel: mugishaalainpaisible/sabyinyo-job v6 (status: COMPLETE). Loss finite for 4022 steps (0.23 -> 0.05).
- Best-of-n = sample 8, keep the first candidate that passes the examples VISIBLE in the prompt (never the hidden tests), score it on the hidden tests; falls back to the greedy answer (inference/verify.py does the same at inference time).

LOCKED test split (241 tasks):

| model | pass@1 greedy | pass@1 sampled | pass@n | best-of-n@1 | py parse | hard viol. greedy / samples |
|---|---|---|---|---|---|---|
| base 1.5B (n=5) | 0.436 | 0.325 | 0.643 | 0.577 | 0.963 | 3 / 28 |
| sft_v1 (n=8) | 0.519 | 0.497 | 0.681 | 0.606 | 1.000 | 0 / 2 |
| sft_v2 (n=8) | 0.519 | 0.509 | 0.705 | 0.614 | 1.000 | 0 / 1 |

Per language, sft_v2 best-of-8 on test: python 0.610, typescript 0.788, bash 0.443 (greedy: 0.573 / 0.663 / 0.317).
Dev split sft_v2: greedy 0.538, best-of-8 0.633.

- Result vs exit gate: pass@1 with verification (0.614) beats Phase 3 on the locked test set (0.519 greedy; 0.606 with the same verification). Gates (greedy): loss finite, 0 hard violations, parse 1.00, behaviour 49/49: PASS.
- Honest reading: test-time verification is the large gain (+9.5 points over plain SFT v1 answers). The RFT retraining itself is small: greedy unchanged, sampled +1.2, pass@8 +2.5, best-of-8 +0.8 (typescript and bash up, python greedy down 4.9). 1286 pass/fail pairs (data/raw/v1_pairs.jsonl, rft_pairs.jsonl) are ready for training/dpo.py; not trained here (one change per run).
- Decision: Phase 4 DONE. Adapter: artifacts/sft_v2. Next: Phase 5 (7B) is running in parallel on sabyinyo-job2.

### job-006 - 2026-12-13 - Phase 3 SFT v1
- Hypothesis: one LoRA run on Data v1 (2002 test-verified rows) beats the untouched base on dev.
- Change vs base: SFT on Data v1 (configs/finetune_sft_v1.yaml: r=16, lr 2e-4 cosine, 2 epochs, effective batch 16, fp16 autocast with fp32 LoRA weights, EOS appended to every sample).
- Attempts: job-004 trained on a stale 5-row dataset version (Kaggle attached the previous upload) -> upload stamps added, kernels refuse stale data; job-005 CUDA OOM at batch 4 -> batch 2 x accum 8 + gradient checkpointing (same effective batch). Neither is a recipe change.
- Commit: 8b09d11+ (local branch claude/roadmap-p1-p5)
- Kernel: mugishaalainpaisible/sabyinyo-job v5 (status: COMPLETE)
- Data: data/processed/sft.jsonl, 2002 rows, rules hash 54091c6f17a4
- Result: loss finite for all 2002 steps (0.26 at step 0, ~0.03-0.10 at the end; cosine decayed to 0). Dev split, n=5:

| lang | pass@1 greedy (base -> sft_v1) | pass@5 | best-of-5 | py parse | hard viol. greedy | hard viol. samples |
|---|---|---|---|---|---|---|
| python | 0.524 -> 0.646 | 0.817 | 0.695 | 1.000 | 0 | 2 |
| typescript | 0.506 -> 0.608 | 0.785 | 0.747 | - | 0 | 0 |
| bash | 0.317 -> 0.342 | 0.506 | 0.418 | - | 0 | 0 |
| all | 0.450 -> 0.533 | 0.704 | 0.621 | 1.000 | 0 | 2 |

  Gates (greedy answers): loss finite PASS; hard violations 0 PASS; Python parse 1.00 >= 0.95 PASS; behaviour cases 49/49 (policy-only) PASS. Two temperature-0.8 samples did not parse (python-parses); reported, not hidden.
- Decision: Phase 3 DONE (beats baseline on dev, +8.3 pass@1). Promote to Phase 4.
- Also produced (Phase 4 input): SFT v1 sampled 8x on the 1722 training tasks; 1406 tasks solved, 2804 test-passing rows (data/raw/rft_verified.jsonl), 651 pass/fail pairs (data/raw/rft_pairs.jsonl). Adapter kept at artifacts/sft_v1 (git-ignored, uploaded with jobs).

### job-003 - 2026-12-13 - Phase 1 test baseline + Phase 2 data generation
- Change vs job-002: generation in fresh worker processes per 64-prompt chunk.
- Kernel: mugishaalainpaisible/sabyinyo-job v2 (status: ERROR at the last step only)
- Result: test baseline complete; teacher generations for all 1722 tasks (one chunk hit CUDA OOM and passed on retry at half batch). The selection step crashed decoding binary output from a candidate; it was re-run locally after fixing the runner (below).
- Runner fixes (eval/execute.py), found while selecting: decode with errors=replace; output to 8 MiB-capped files; 1 GiB address-space cap (python/bash), 512 MB heap (node); candidates run as `nobody` with a 256-process cap and the whole process group is killed after every run (a recursive Bash candidate had fork-bombed the container).

Baseline, Qwen2.5-Coder-1.5B untouched, LOCKED test split (n=5, T=0.8):

| lang | tasks | pass@1 greedy | pass@1 sampled | pass@5 | best-of-5 | py parse | hard viol. (greedy) |
|---|---|---|---|---|---|---|---|
| python | 82 | 0.549 | 0.422 | 0.744 | 0.561 | 0.963 | 3 |
| typescript | 80 | 0.500 | 0.355 | 0.713 | 0.775 | - | 0 |
| bash | 79 | 0.253 | 0.192 | 0.468 | 0.392 | - | 0 |
| all | 241 | 0.436 | 0.325 | 0.643 | 0.577 | 0.963 | 3 |

Phase 1 exit: baseline table recorded (dev in job-002, test above). Phase 1 DONE.

Data v1 (Phase 2): 1722 tasks (MBPP 962 py, MultiPL-E 384 ts / 376 sh; 23 dropped for overlap with eval tasks).
Teacher Qwen2.5-Coder-7B-Instruct (4-bit), 1 greedy + 4 samples per task; example-usage lines stripped, every kept answer re-run against the hidden tests.

| lang | tasks | solved | candidates passing | rows kept (cap/task) |
|---|---|---|---|---|
| python | 962 | 786 | 2396/3579 | 786 (1) |
| typescript | 384 | 330 | 804/1124 | 561 (2) |
| bash | 376 | 251 | 924/1818 | 655 (3) |

`tools/build_rules.py filter`: kept 2002, dropped 0, soft violations 0 (rules hash 54091c6f17a4). Rejects reviewed: none; spot checks clean; 14 answers containing expected-output literals checked by hand (MBPP expects exact strings, not hard-coding). 635 pass/fail pairs saved (data/raw/v1_pairs.jsonl) for DPO. Licenses: data/LICENSES.md. Phase 2 DONE.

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
