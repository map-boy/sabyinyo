#!/usr/bin/env bash
# Phase 1: untouched base model on dev and the locked test set.
set -euo pipefail
python tools/build_rules.py build
python -m eval.code_eval --split dev --limit 2 --n 2 --out "$OUT/smoke.json"
for split in dev test; do
  python -m eval.code_eval --split "$split" --model Qwen/Qwen2.5-Coder-1.5B --n 5 \
    --title "baseline Qwen2.5-Coder-1.5B $split" --out "$OUT/baseline_$split.json"
done
