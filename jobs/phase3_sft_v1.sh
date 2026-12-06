#!/usr/bin/env bash
# Phase 3: one LoRA run on Data v1 (data/processed/sft.jsonl), then eval on dev.
set -euo pipefail
python tools/build_rules.py build
wc -l data/processed/sft.jsonl
python -m training.finetune --config configs/finetune_sft_v1.yaml --out-dir "$OUT/sft_v1" --no-resume
ADAPTER=$(ls -d "$OUT"/sft_v1/step_* | sort -t_ -k2 -n | tail -1)
# keep only the adapter (drop optimizer state) to keep the output small
rm -f "$ADAPTER/training_state.pt"
python -m eval.code_eval --split dev --model Qwen/Qwen2.5-Coder-1.5B --adapter "$ADAPTER" --n 5 \
  --title "sft_v1 dev" --out "$OUT/sft_v1_dev.json"
