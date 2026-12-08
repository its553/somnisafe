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
# multimodal revision: posterior EEG, EOG, EMG; certified, online and feedback gates
run mm_cache      $PY scripts/build_mm_cache.py --jobs 8
run mm_detect     $PY scripts/mm_detect.py
FEAT=data/cache/features_mm_w30.parquet
run rev_mm_late   $PY scripts/revision.py --features $FEAT --model late --stage
run rev_mm_early  $PY scripts/revision.py --features $FEAT --model logreg --stage --fracs 0.3 --no-retrain
run rev_mm_cf     $PY scripts/revision.py --features $FEAT --model late --stage --modalities cf --fracs 0.3 --no-retrain
for d in 0 0.25 0.5 0.75 1 1.5 2; do
  run synth_$d    $PY scripts/revision.py --features $FEAT --model logreg --stage --modalities cf --fracs 0.3 --no-retrain --synth-delta $d
  run synthv_$d   $PY scripts/revision.py --features $FEAT --model logreg --stage --modalities cf --fracs 0.3 --no-retrain --synth-delta $d --synth-vary
done
for t in mm_late_all_stage mm_logreg_all_stage mm_late_all_stage_cf; do run ana_$t $PY scripts/rev_analysis.py --tag $t; done
run site_mm       $PY scripts/site_analysis.py --tag mm_late_all_stage
run synth_ana     $PY scripts/synth_analysis.py
run synthv_ana    $PY scripts/synth_analysis.py --vary
run streams       $PY scripts/stream_analysis.py
run gates_table   $PY scripts/all_gates_table.py
run harmonise     $PY scripts/harmonise.py
run cost          $PY scripts/cost_analysis.py
run lockout       $PY scripts/lockout_check.py
run rev_mm_strict $PY scripts/revision.py --features $FEAT --model late --stage --labels strict --fracs 0.3 --no-retrain
run ana_mm_strict $PY scripts/rev_analysis.py --tag mm_late_strict_stage
run certify       $PY scripts/certify_budget.py
run mm_figs       $PY scripts/make_mm_figures.py
# third revision: statistics, replay, ablations, sweep, supplement
run leakage       $PY scripts/leakage_check.py
run stats         $PY scripts/stats_primary.py
run ablation      $PY scripts/feature_ablation.py
run replay        $PY scripts/feedback_replay.py
run sweep         bash scripts/synth_sweep.sh
run sweep_ana     $PY scripts/synth_sweep_analysis.py
run mm_figs2      $PY scripts/make_mm_figures.py
run matched       $PY scripts/matched_operating.py
run supplement    $PY scripts/make_supplement.py
stage "ALL_DONE"
