#!/usr/bin/env bash
set -euo pipefail
python -m eval.code_eval --split dev --limit 3 --n 2 --out "$OUT/smoke.json"
