#!/usr/bin/env bash
# Phase 1 baseline (untouched base model, dev + locked test) and Phase 2 data
# generation (teacher Qwen2.5-Coder-7B-Instruct, Apache-2.0, 4-bit) + execution check.
set -euo pipefail
pip install -q "bitsandbytes>=0.45"
python tools/build_rules.py build
# fail fast on setup problems
python -m eval.code_eval --split dev --limit 2 --n 2 --out "$OUT/smoke.json"
python data/scripts/build_data_v1.py generate --load-in-4bit --limit 4 --n 1 --gens "$OUT/smoke_gens.json"

for split in dev test; do
  python -m eval.code_eval --split "$split" --model Qwen/Qwen2.5-Coder-1.5B --n 5 \
    --title "baseline Qwen2.5-Coder-1.5B $split" --out "$OUT/baseline_$split.json"
done

python data/scripts/build_data_v1.py generate --load-in-4bit --n 4 --gens "$OUT/v1_gens.json"
python data/scripts/build_data_v1.py select --gens "$OUT/v1_gens.json" --out "$OUT/v1_verified.jsonl"
