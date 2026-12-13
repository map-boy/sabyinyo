#!/usr/bin/env bash
# Run one job script from jobs/ on Kaggle (T4 x2) against the LOCAL working tree.
#
#   tools/kaggle_job.sh jobs/baseline.sh "phase1 baseline"
#
# 1. copies every tracked + untracked-not-ignored file (never hf-secret/) into a
#    staging dir and uploads it as a new version of the private dataset
#    mugishaalainpaisible/sabyinyo-code;
# 2. writes JOB into kaggle_kernel_job/job_run.py (staged copy) and pushes the
#    kernel mugishaalainpaisible/sabyinyo-job with the T4 accelerator;
# 3. polls until the kernel ends and downloads the output to kaggle_output_job/<stamp>/.
set -euo pipefail
JOB=${1:?job script, e.g. jobs/baseline.sh}
MSG=${2:-$JOB}
OWNER=mugishaalainpaisible
DS=$OWNER/sabyinyo-code
KERNEL=$OWNER/${KERNEL_SLUG:-sabyinyo-job}   # KERNEL_SLUG=sabyinyo-job2 runs a second job in parallel
ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=${STAGE:-$(mktemp -d)}
STAMP=$(date -u +%Y%m%d-%H%M%S)
cd "$ROOT"
[ -f "$JOB" ] || { echo "no such job: $JOB" >&2; exit 1; }

# --- 1. dataset -------------------------------------------------------------
mkdir -p "$STAGE/ds/sabyinyo"
git ls-files -co --exclude-standard -z | grep -zv -e '^hf-secret/' -e '^kaggle_output' \
  | xargs -0 -I{} cp --parents {} "$STAGE/ds/sabyinyo/"
# trained adapters are git-ignored (large binaries) but later jobs need them
[ -d artifacts ] && cp -r artifacts "$STAGE/ds/sabyinyo/"
UPLOAD_STAMP="$STAMP-$(git rev-parse --short HEAD)-$RANDOM"
echo "$UPLOAD_STAMP" > "$STAGE/ds/sabyinyo/UPLOAD_STAMP"
cat > "$STAGE/ds/dataset-metadata.json" <<EOF
{"title": "sabyinyo-code", "id": "$DS", "licenses": [{"name": "other"}]}
EOF
if kaggle datasets status "$DS" >/dev/null 2>&1; then
  kaggle datasets version -p "$STAGE/ds" -m "$MSG" --dir-mode tar -q
else
  kaggle datasets create -p "$STAGE/ds" --dir-mode tar -q
fi
for _ in $(seq 60); do
  st=$(kaggle datasets status "$DS" 2>/dev/null || true)
  [[ "$st" == *ready* ]] && break
  sleep 10
done
echo "[dataset] $DS: $st (stamp $UPLOAD_STAMP)"
# "ready" can still mean the previous version is what kernels get; give Kaggle time
sleep "${DATASET_SETTLE:-180}"

# --- 2. kernel ----------------------------------------------------------------
mkdir -p "$STAGE/k"
sed -e "s#mugishaalainpaisible/sabyinyo-job\"#$KERNEL\"#" -e "s#\"sabyinyo-job\"#\"${KERNEL_SLUG:-sabyinyo-job}\"#" \
  kaggle_kernel_job/kernel-metadata.json > "$STAGE/k/kernel-metadata.json"
sed -e "s#^JOB = .*#JOB = \"$JOB\"#" -e "s#^STAMP = .*#STAMP = \"$UPLOAD_STAMP\"#" \
  kaggle_kernel_job/job_run.py > "$STAGE/k/job_run.py"
# Kaggle allows 2 concurrent GPU sessions per account; other projects may hold
# them, so retry (never cancel someone else's session).
for i in $(seq 120); do
  out=$(kaggle kernels push -p "$STAGE/k" --accelerator NvidiaTeslaT4 2>&1 || true)
  echo "$out" | tail -2
  if ! grep -qiE "error|maximum" <<<"$out"; then break; fi
  [ "$i" = 120 ] && { echo "[kernel] push kept failing" >&2; exit 1; }
  sleep 300
done
echo "[kernel] pushed $KERNEL with JOB=$JOB"

# --- 3. wait + download -----------------------------------------------------
[ "${NO_WAIT:-0}" = 1 ] && exit 0
sleep 60
while true; do
  st=$(kaggle kernels status "$KERNEL" 2>&1 || true)
  echo "[$(date -u +%H:%M:%S)] $st"
  case "$st" in
    *COMPLETE*|*ERROR*|*CANCEL*) break ;;
  esac
  sleep 120
done
OUTDIR=kaggle_output_job/$STAMP
mkdir -p "$OUTDIR"
kaggle kernels output "$KERNEL" -p "$OUTDIR" >/dev/null 2>&1 || true
python3 -c "import json,sys; print(''.join(e.get('data','') for e in json.load(open(sys.argv[1]))))" \
  "$OUTDIR/${KERNEL_SLUG:-sabyinyo-job}.log" > "$OUTDIR/log.txt" 2>/dev/null || true
echo "[done] $st -> $OUTDIR"
