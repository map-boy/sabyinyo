# sabyinyo - agent entry point

Before doing anything, read in this order:
1. README.md (sections 0-1 are mandatory: mission and hard guardrails)
2. rules/rules.yaml, then the files in rules/style, rules/safety, rules/stack, rules/eval
3. docs/RUNS.md (last 3 runs) and docs/MODEL_SPEC.md
4. configs/finetune_config.yaml

Non-negotiable:
- Never read, print, copy or commit anything in hf-secret/ (it holds a live HF write token).
- Local machine has no GPU. Train only on Kaggle (see README section 5).
- Evidence first: run a read-only scan, then one patch. Back up files to backups/ before editing; write scan output to recon/.
- Change one thing per training run and log every run in docs/RUNS.md.
- Never weaken rules/safety or the eval gates in rules/rules.yaml to get a pass. Ask the human.

Current plan: docs/ROADMAP.md (work on the earliest unfinished phase). Prompt format: docs/PROMPTING.md.