#!/usr/bin/env bash
# Phase 5: same data (v2) on a larger base, Qwen2.5-Coder-7B (Apache-2.0), 4-bit QLoRA.
# Order: train -> eval fine-tuned on the locked test -> eval untouched 7B (least important last).
set -euo pipefail
pip install -q "bitsandbytes>=0.45"
python tools/build_rules.py build
wc -l data/processed/sft_v2.jsonl
python -m training.finetune --config configs/finetune_sft7b_v2.yaml --out-dir "$OUT/sft7b_v2" --no-resume
ADAPTER=$(ls -d "$OUT"/sft7b_v2/step_* | sort -t_ -k2 -n | tail -1)
find "$OUT/sft7b_v2" -name training_state.pt -delete
ls -d "$OUT"/sft7b_v2/step_* | sort -t_ -k2 -n | head -n -1 | xargs -r rm -rf
python -m eval.code_eval --split test --model Qwen/Qwen2.5-Coder-7B --load-in-4bit --adapter "$ADAPTER" \
  --n 8 --batch-seqs 32 --title "sft7b_v2 test" --out "$OUT/sft7b_v2_test.json"
python -m eval.code_eval --split test --model Qwen/Qwen2.5-Coder-7B --load-in-4bit --n 8 --batch-seqs 32 \
  --title "base 7B test" --out "$OUT/base7b_test.json"
