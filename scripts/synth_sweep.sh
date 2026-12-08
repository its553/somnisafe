#!/usr/bin/env bash
# Semi-synthetic sensitivity sweep: marker strength x site-shift size x marker seed x local share.
# Runs at most 8 jobs at a time. Usage: bash scripts/synth_sweep.sh
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe -I"
F=data/cache/features_mm_w30.parquet
jobs=0
for shift in mild base strong; do for s in 1 2 3; do for d in 0 0.5 1 1.5 2 2.5 3; do
  $PY scripts/revision.py --features $F --model logreg --stage --modalities cf --fracs 0.1,0.3,0.5 --no-retrain \
      --seeds 3 --synth-delta $d --synth-shift $shift --synth-seed $s > results/log_sweep_${shift}_${s}_${d}.txt 2>&1 &
  jobs=$((jobs+1)); if [ $jobs -ge 8 ]; then wait -n; jobs=$((jobs-1)); fi
done; done; done
wait
echo SWEEP_DONE
