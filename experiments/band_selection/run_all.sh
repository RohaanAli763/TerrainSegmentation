#!/bin/sh
# The 18 baseline runs: 3 inputs x 3 seeds x 2 models, 150 epochs each. Skips runs already finished.
cd "$(dirname "$0")"
PY="../../.venv/Scripts/python.exe"
for seed in 0 1 2; do
  for ch in rgb hsi rgb+hsi; do
    n=$(echo $ch | sed 's/+/_/')
    [ -f run_unet_${n}_e150_s$seed.json ] || "$PY" fast.py $ch 150 $seed >> log.txt 2>&1
    [ -f run_resnet34_${n}_e150_s$seed.json ] || "$PY" fast.py $ch 150 $seed model=resnet34 lr=3e-4 >> log.txt 2>&1
  done
done
echo ALL DONE >> log.txt
