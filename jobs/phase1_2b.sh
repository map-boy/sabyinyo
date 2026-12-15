#!/usr/bin/env bash
# Rest of Phase 1+2 after run 1 (dev baseline done; test sampling was OOM-killed):
# test-split baseline, then Phase 2 data generation and verification.
set -euo pipefail
pip install -q "bitsandbytes>=0.45"
python tools/build_rules.py build
python -m eval.code_eval --split test --model Qwen/Qwen2.5-Coder-1.5B --n 5 \
  --title "baseline Qwen2.5-Coder-1.5B test" --out "$OUT/baseline_test.json"
python data/scripts/build_data_v1.py generate --load-in-4bit --n 4 --gens "$OUT/v1_gens.json"
python data/scripts/build_data_v1.py select --gens "$OUT/v1_gens.json" --out "$OUT/v1_verified.jsonl" \
  --pairs-out "$OUT/v1_pairs.jsonl"
