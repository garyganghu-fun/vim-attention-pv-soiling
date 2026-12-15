#!/usr/bin/env bash
# Runs every experiment listed in a config file, for every seed, then builds the summary table.
#
#   CONFIG=configs/screen.txt  SEEDS="0"     OUT_DIR=results_screen_2class  ... bash run_ablation.sh
#   CONFIG=configs/confirm.txt SEEDS="0 1 2" OUT_DIR=results_final_2class   ... bash run_ablation.sh
#
# Config file format: one experiment per line,  name | train.py arguments
# Lines starting with # are ignored, so you can switch experiments on/off by (un)commenting.
# Finished runs (metrics.json exists) are skipped, so the script can be restarted safely.
# Long runs: start inside tmux, or  nohup bash run_ablation.sh > ablation.log 2>&1 &
set -uo pipefail

CONFIG=${CONFIG:-configs/screen.txt}
DATA_DIR=${DATA_DIR:-data/data2c}
SPLIT_CSV=${SPLIT_CSV:-splits/splits.csv}
SEEDS=${SEEDS:-"0"}
OUT_DIR=${OUT_DIR:-results}
EXTRA=${EXTRA:-""}          # e.g. EXTRA="--batch-size 32 --workers 8 --no-test"

COMMON="--data-dir $DATA_DIR --split-csv $SPLIT_CSV --out-dir $OUT_DIR $EXTRA"
echo "config=$CONFIG seeds=[$SEEDS] out=$OUT_DIR extra=[$EXTRA]"

while IFS= read -r line || [ -n "$line" ]; do
  line="${line%%$'\r'}"
  [[ -z "${line// }" || "$line" =~ ^[[:space:]]*# ]] && continue
  name="$(echo "${line%%|*}" | xargs)"; cargs="${line#*|}"
  for seed in $SEEDS; do
    if [ -f "$OUT_DIR/$name/seed$seed/metrics.json" ]; then
      echo ">>> skip $name seed $seed (done)"; continue
    fi
    echo ">>> $name seed $seed   [$(date)]"
    python train.py $COMMON $cargs --seed "$seed" --run-name "$name" < /dev/null \
      || echo "!!! FAILED: $name seed $seed"
  done
done < "$CONFIG"

python summarize.py --results "$OUT_DIR" --out "$OUT_DIR/summary"
