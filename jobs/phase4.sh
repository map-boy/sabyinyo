#!/usr/bin/env bash
# Phase 4: retrain on v1 + verified self-samples (RFT), compare with SFT v1 on the
# LOCKED test set, with and without test-time verification (best-of-n).
set -euo pipefail
python tools/build_rules.py build
wc -l data/processed/sft_v2.jsonl
python -m training.finetune --config configs/finetune_sft_v2.yaml --out-dir "$OUT/sft_v2" --no-resume
ADAPTER=$(ls -d "$OUT"/sft_v2/step_* | sort -t_ -k2 -n | tail -1)
rm -f "$ADAPTER/training_state.pt"
python -m eval.code_eval --split dev --adapter "$ADAPTER" --n 8 --title "sft_v2 dev" --out "$OUT/sft_v2_dev.json"
python -m eval.code_eval --split test --adapter "$ADAPTER" --n 8 --title "sft_v2 test" --out "$OUT/sft_v2_test.json"
python -m eval.code_eval --split test --adapter artifacts/sft_v1 --n 8 --title "sft_v1 test" --out "$OUT/sft_v1_test.json"
