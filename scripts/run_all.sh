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
# revision: all gates on identical test subjects, controls, CNN
run lab_shift     $PY scripts/lab_shift.py
run detect_extra  $PY scripts/detect_extra.py
run rev_main      $PY scripts/revision.py
run rev_strict    $PY scripts/revision.py --labels strict --fracs 0.3 --no-retrain
run rev_stage     $PY scripts/revision.py --stage --fracs 0.3 --no-retrain
for t in logreg_all logreg_strict logreg_all_stage; do run ana_$t $PY scripts/rev_analysis.py --tag $t; done
run windows       $PY scripts/build_windows.py
run detect_cnn    $PY scripts/detect_extra.py --cnn --seeds 3 --max-folds 1
run rev_cnn       $PY scripts/revision.py --model cnn --seeds 3 --fracs 0.3 --no-retrain
run ana_cnn       $PY scripts/rev_analysis.py --tag cnn_all
run rev_figs      $PY scripts/make_rev_figures.py
stage "ALL_DONE"
