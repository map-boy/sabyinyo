#!/usr/bin/env bash
# Wait for the sabyinyo-job kernel to finish and download its output.
#   tools/kaggle_wait.sh [outdir]
set -euo pipefail
KERNEL=mugishaalainpaisible/${KERNEL_SLUG:-sabyinyo-job}
OUTDIR=${1:-kaggle_output_job/$(date -u +%Y%m%d-%H%M%S)}
cd "$(dirname "$0")/.."
while true; do
  st=$(kaggle kernels status "$KERNEL" 2>&1 || true)
  echo "[$(date -u +%H:%M:%S)] $st"
  case "$st" in *COMPLETE*|*ERROR*|*CANCEL*) break ;; esac
  sleep 120
done
mkdir -p "$OUTDIR"
kaggle kernels output "$KERNEL" -p "$OUTDIR" >/dev/null 2>&1 || true
python3 -c "import json,sys; print(''.join(e.get('data','') for e in json.load(open(sys.argv[1]))))" \
  "$OUTDIR/${KERNEL_SLUG:-sabyinyo-job}.log" > "$OUTDIR/log.txt" 2>/dev/null || true
echo "[done] $st -> $OUTDIR"
