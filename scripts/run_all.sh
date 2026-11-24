#!/usr/bin/env bash
# Full experiment pipeline after the w30 cache exists. Logs stage markers to results/pipeline.log.
# Usage: bash scripts/run_all.sh [--skip-w30-cache]
set -u
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe -I -u"
LOG=results/pipeline.log
mkdir -p results
stage() { echo "$(date +%H:%M:%S) STAGE $*" | tee -a "$LOG"; }
run() {  # run a step, report OK/FAILED, keep going
  local name=$1; shift
  if "$@" > "results/log_${name}.txt" 2>&1; then stage "OK $name"; else stage "FAILED $name (see results/log_${name}.txt)"; fi
}

if [ "${1:-}" != "--skip-w30-cache" ]; then
  run cache_w30 $PY scripts/build_cache.py --win 30
fi
run det_w30      $PY scripts/run_detection.py --features data/cache/features_w30.parquet
run det_w30_REM  $PY scripts/run_detection.py --features data/cache/features_w30.parquet --stage REM
run fig_w30      $PY scripts/make_figures.py --tag features_w30
run fig_w30_REM  $PY scripts/make_figures.py --tag features_w30_REM
for w in 15 60; do
  run cache_w$w  $PY scripts/build_cache.py --win $w
  run det_w$w    $PY scripts/run_detection.py --features data/cache/features_w$w.parquet
done
stage "ALL_DONE"
