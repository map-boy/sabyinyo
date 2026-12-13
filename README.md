# sabyinyo

Code-generation model (Python, TypeScript, Bash, English) by Mugisha Alain Paisible (Gold) - VAF UBWENGE TECH.
Active path: LoRA fine-tune of `Qwen/Qwen2.5-Coder-1.5B` on Kaggle (Path C). From-scratch pretraining (Path A, 125M) is a learning side-track.

Checkpoints: https://huggingface.co/map-boy/sabyinyo-codegen
Datasets: https://huggingface.co/datasets/map-boy/sabyinyo-data
CI: https://github.com/map-boy/sabyinyo/actions

---

## 0. Mission and how to work (read first, agent)

Goal: a model that writes the code the owner wants, in the owner's style, under the owner's rules. The rules are not buried in code: they are files in `rules/` that the owner edits. Your job is to turn those rules into data, training runs and eval results, and to log everything.

Read in order: this README, `rules/rules.yaml` and the rule files, `docs/RUNS.md` (last 3 runs), `docs/MODEL_SPEC.md`, `configs/finetune_config.yaml`.

Working method:
- Evidence first. You cannot see the owner's machine; terminal output is the only source of facts. Run one read-only scan that batches many probes, then one patch built from what it showed.
- Back up every file you edit to `backups/<timestamp>/`. Write scan output to `recon/`. Never put these in the repo root.
- One change per training run. Log every run in `docs/RUNS.md`.
- Prefer small diffs. Do not refactor `training/` or `model/` while debugging a run.

## 1. Hard guardrails

- NEVER read, print, copy or commit anything in `hf-secret/` (live HF write token in `hf_token_write.txt`). Never put a token in a file, log, notebook output or commit message.
- Never `git add .` or `git add -A`. Run `git status` and add files by path.
- No force-push. Never delete the HF repos, datasets or checkpoints.
- Do not weaken `rules/safety/` or the `gates:` in `rules/rules.yaml` to get a passing run. Ask the owner.
- Ask the owner before: changing `base_model`, publishing weights as the main model, or anything that spends paid compute.
- The local machine has no GPU. Do not try to train locally.

## 2. Environment facts

| Where | Facts |
|---|---|
| Local | Windows, PowerShell 5.1, Python 3.12, torch 2.11 CPU, transformers 5.4.0. Use for lint, tests, data tooling and the rules tool only. |
| Kaggle | GPU is a P100 (sm_60, 16 GB): no native bf16, and Kaggle's current torch dropped sm_60 kernels. `kaggle_kernel_finetune/finetune_run.py` force-installs `torch==2.4.1` (cu121) and aligns torchvision/torchaudio before importing anything. Eager attention is forced. 4-bit is off. |
| Resume | Checkpoints (weights, optimizer, scheduler, step, RNG, config) are pushed to the HF model repo, so a run can resume on Colab or Kaggle. |
| Kaggle identity | kernel `mugishaalainpaisible/sabyinyo-finetune-v1`, secret dataset `mugishaalainpaisible/hf-secret` (mounted at `/kaggle/input/hf-secret`). |

## 3. Repo map

| Path | Purpose |
|---|---|
| `rules/` | EDITABLE rules system (section 4). Source of truth for behaviour. |
| `tools/build_rules.py` | Compiles rules into prompt, filters and eval checklist. |
| `configs/` | `finetune_config.yaml` (Path C), `train_config.yaml` / `model_config.yaml` / `tokenizer_config.yaml` (Path A) |
| `data/` | `raw/` (new samples), `processed/sft.jsonl` (training file), `scripts/` (scrape, clean, tokenize) |
| `training/` | `finetune.py` (LoRA), `checkpointing.py`, `launch.py`, `pretrain.py`, `dpo.py` |
| `eval/` | `run_eval.py`, `harness.py`, `behavior_eval.py` + `behavior_cases.jsonl`, `humaneval_runner.py`, `smoke_test.py` |
| `inference/` | `generate.py`, `policy.py` (decision layer), `identity.py`, `serve.py` |
| `kaggle_kernel_finetune/` | The kernel that runs Path C on Kaggle |
| `kaggle_kernel/` | Legacy Path A pretrain kernel |
| `docs/` | `MODEL_SPEC.md` (behaviour rules), `FINDINGS.md`, `MVP_ARCHITECTURE.md`, `RUNS.md` (run log) |
| `watch_finetune.ps1` | Polls the kernel, downloads the log on failure into `kaggle_output_watch/` |
| `archive/`, `recon/`, `backups/` | Git-ignored scratch (old Kaggle outputs, scans, patch backups) |

`docs/MODEL_SPEC.md` and `inference/policy.py` already hold behaviour rules. Do not duplicate them: when a rule belongs in training data, express it in `rules/` and note the link to the spec section. If the two disagree, stop and ask the owner.

## 4. The rules system

A rule is one small YAML file. Four folders:

- `rules/style/`: how generated code must look
- `rules/safety/`: what the model must never produce (usually `severity: hard`)
- `rules/stack/`: preferred languages, frameworks, dependencies
- `rules/eval/`: checks applied to model output at eval time

To add a rule: copy `rules/_template.yaml` into one of the folders, fill it in, run the build. To turn one off without deleting it, add its id to `disabled:` in `rules/rules.yaml`. To reorder, use `priority_overrides:` there.

Severity:
- `hard`: samples that violate it are dropped from training data, and any violation in eval fails the run.
- `soft`: counted and reported, never silently dropped.

Check types: `none`, `regex_forbid`, `regex_require`, `python_syntax`, `max_lines`.

Commands:

    python tools/build_rules.py check
    python tools/build_rules.py build
    python tools/build_rules.py filter data/raw/NEW.jsonl data/processed/sft.jsonl --bake-system

`build` writes `rules/_compiled/system_prompt.txt`, `rules_active.json` and `eval_checklist.md`, and prints a rules hash to record in the run log. `filter` writes the kept rows to the output file and the dropped ones, with reasons, to `*.rejects.jsonl`. Output rows contain only `prompt` and `response`, which is what `finetune.py` reads.

`--bake-system` prepends the compiled system prompt to every training prompt, because the current `prompt_template` has no system slot. If you use it, `inference/generate.py` must prepend the same text at inference time. Check that before enabling it, and do not change `finetune.py` for this.

## 5. The training loop

1. Data: write or collect samples as JSONL (`{"prompt": ..., "response": ...}`, optional `"lang"`) into `data/raw/`. Write each sample so it follows the rules; vary the tasks, do not repeat templates.
2. `python tools/build_rules.py build`, then `filter` into `data/processed/sft.jsonl`. Read the rejects file: a high drop rate means the samples or the rule are wrong.
3. Pre-flight: `ruff check .` and the steps in `.github/workflows/ci.yml` (that file is the canonical way to run the smoke test and spec checks).
4. Commit by path and push, because the kernel clones from GitHub:

       git add data/processed/sft.jsonl configs/finetune_config.yaml
       git commit -m "run-NNN: <one-line change>"
       git push

5. Launch and watch:

       kaggle kernels push -p kaggle_kernel_finetune
       .\watch_finetune.ps1

   On failure the script downloads the log to `kaggle_output_watch/`; read the Traceback section before changing anything.
6. Evaluate: `python -m eval.run_eval` (entry point `sabyinyo-eval`) against the checkpoint from the HF repo. Also check generated samples against `rules/_compiled/eval_checklist.md`.
7. Log the run in `docs/RUNS.md`, then decide: promote, retry with one named change, or abandon.

## 6. Definition of done

A run counts as done only if it meets the `gates:` in `rules/rules.yaml`:

- loss is finite for the whole run
- zero hard-rule violations in eval output
- Python parse rate >= 0.95
- behaviour cases pass rate >= 0.90 (`eval/behavior_cases.jsonl`)

The owner moves the gates. You report against them.

## 7. Current state (2026-12-13; details and numbers in docs/RUNS.md)

- Phases 0-5 of docs/ROADMAP.md are done.
- Eval suite: `eval/tasks/` (481 HumanEval / MultiPL-E tasks in Python, TypeScript, Bash; dev 240 / locked test 241), scored by execution with `python -m eval.code_eval`.
- Locked test, 1.5B: base pass@1 0.436 -> SFT v1 0.519 -> SFT v2 + best-of-8 verification 0.614; 0 hard-rule violations and parse rate 1.00 after SFT.
- Locked test, 7B (Phase 5, `artifacts/sft7b_v2`): pass@1 0.685 greedy, 0.718 best-of-8 (python 0.80, typescript 0.84, bash 0.51), 0 rule violations. Best model; needs a GPU.
- Data: `data/processed/sft.jsonl` (Data v1, 2002 test-verified rows) and `sft_v2.jsonl` (4022 rows = v1 + verified self-samples). Sources and licenses: `data/LICENSES.md`.
- GPU jobs run on Kaggle T4 x2 via `tools/kaggle_job.sh jobs/<job>.sh` (kernel `sabyinyo-job`, code shipped as the private dataset `sabyinyo-code`, nothing pushed to HF). P100 is retired; the old fp16/P100 notes no longer apply.
- Trained adapters live in `artifacts/` (git-ignored; copies in the Kaggle dataset and kernel outputs). They are NOT published to HF: the owner decides that.
- `kaggle_kernel/`, `kaggle_kernel_finetune/`, `watch*.ps1` are the legacy paths.

### Use the model (MVP)

    python -m inference.cli --lang python \
        --task "Return the n-th Fibonacci number (fib(0) = 0)." \
        --signature "def fib(n: int) -> int" \
        --example "fib(10) == 55" --example "fib(1) == 1"

It samples up to 8 candidates from base + `artifacts/sft_v2`, runs each against your examples in a sandbox (memory, output, process and time caps; runs as `nobody` when root) and prints the first that passes. Exit code 2 means nothing passed: escalate. Works on CPU (slow, ~2-3 min) or GPU.

Stronger 7B model (GPU with ~6 GB+, `pip install bitsandbytes`): add
`--model Qwen/Qwen2.5-Coder-7B --adapter artifacts/sft7b_v2 --load-in-4bit`.

## 8. Install (for tooling and CI)

    pip install -e .                 # core: yaml, huggingface_hub, tokenizers
    pip install -e ".[finetune]"     # transformers, peft, datasets, bitsandbytes (Linux)
    pip install -e ".[pretrain]"     # datasets, sentencepiece

`pyproject.toml` deliberately does not pin torch: Colab and Kaggle ship a CUDA-matched build and pip must not replace it.

## 9. Run log

Every run gets an entry in `docs/RUNS.md` (template inside): hypothesis, the single change, commit, kernel status, data and rules hash, result against the gates, decision.

## 10. Roadmap and prompting

- `docs/ROADMAP.md`: phases from plumbing to a verified code specialist, each with an exit gate. Work on the earliest unfinished phase only.
- `docs/PROMPTING.md`: the prompt contract used for training data, eval tasks and real requests.