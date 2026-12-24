#!/bin/sh
# Trains every band subset listed in queue_all.txt (made by make_queue.py). Skips runs already finished.
cd "$(dirname "$0")"
PY="../../.venv/Scripts/python.exe"
tr -d '\r' < queue_all.txt > queue_clean.txt
while read bands seed; do
  n=$(echo $bands | sed 's/,/-/g')
  if [ -f "run_resnet34_${n}_e150_s$seed.json" ]; then echo "skip $n s$seed"; else "$PY" fast.py $bands 150 $seed model=resnet34 lr=3e-4 >> log_bands.txt 2>&1; fi
done < queue_clean.txt
echo FINISHED >> log_bands.txt
