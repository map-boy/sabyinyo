#!/usr/bin/env bash
# Phase 5: same data/recipe as Phase 4 on a larger base (Qwen2.5-Coder-7B, 4-bit QLoRA).
set -euo pipefail
pip install -q "bitsandbytes>=0.45"
python tools/build_rules.py build
python -m eval.code_eval --split test --model Qwen/Qwen2.5-Coder-7B --load-in-4bit --n 8 --batch-seqs 32 \
  --title "baseline 7B test" --out "$OUT/base7b_test.json"
python -m training.finetune --config configs/finetune_sft7b_v2.yaml --out-dir "$OUT/sft7b_v2" --no-resume
ADAPTER=$(ls -d "$OUT"/sft7b_v2/step_* | sort -t_ -k2 -n | tail -1)
rm -f "$ADAPTER/training_state.pt"
python -m eval.code_eval --split test --model Qwen/Qwen2.5-Coder-7B --load-in-4bit --adapter "$ADAPTER" \
  --n 8 --batch-seqs 32 --title "sft7b_v2 test" --out "$OUT/sft7b_v2_test.json"
