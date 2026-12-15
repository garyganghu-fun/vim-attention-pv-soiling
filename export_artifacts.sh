#!/usr/bin/env bash
# Copy the paper's configs, splits and results (no images, no checkpoints) from the working
# folder where the experiments were run into this repository.
#
#   cd ~/solar_vim && source .venv/bin/activate      # the working folder with results_*/
#   REPO=~/vim-attention-pv-soiling bash $REPO/export_artifacts.sh
#
# Set RESULTS to the result folders to export (default: the ones used in the paper).
set -euo pipefail

REPO=${REPO:?set REPO to the repository folder}
WORK=${WORK:-$PWD}
DATA_DIR=${DATA_DIR:-$WORK/data2c}
RESULTS=${RESULTS:-"results_screen_2class results_final_2class results_tuned_2class results_scene_2class"}

cd "$WORK"
mkdir -p "$REPO/configs" "$REPO/splits" "$REPO/results" "$REPO/data"

# 1. configs actually used
cp -v configs/*.txt "$REPO/configs/"

# 2. split files (2-class only) and duplicate report
for f in splits/splits_2class.csv splits/splits_2class_duplicates.json splits/splits_2class_scene*.csv \
         splits/splits_2class_scene*.json; do
  [ -e "$f" ] && cp -v "$f" "$REPO/splits/"
done

# 3. results: summaries, per-run metrics, per-image predictions, training curves
for r in $RESULTS; do
  [ -d "$r" ] || { echo "skip $r (not found)"; continue; }
  mkdir -p "$REPO/results/$r"
  cp "$r"/summary*.{md,csv} "$REPO/results/$r/" 2>/dev/null || true
  for run in "$r"/*/seed*/; do
    [ -f "$run/metrics.json" ] || continue
    dst="$REPO/results/${run%/}"
    mkdir -p "$dst"
    cp "$run"/metrics.json "$run"/predictions_*.csv "$dst/" 2>/dev/null || true
    m=$(ls "$run"/csv/*/metrics.csv 2>/dev/null | head -1 || true)
    [ -n "$m" ] && cp "$m" "$dst/train_log.csv"
  done
  echo "exported $r"
done

# 4. analysis tables (no image figures: those contain dataset images)
if [ -d figures ]; then
  mkdir -p "$REPO/results/analysis"
  find figures -maxdepth 2 \( -name "*.csv" -o -name "*.md" \) -exec cp -v {} "$REPO/results/analysis/" \;
fi

# 5. remove machine-specific absolute paths from metrics.json (args.data_dir etc.)
python - "$REPO/results" "$WORK" <<'EOF'
import json, os, sys
root, work = sys.argv[1], os.path.abspath(sys.argv[2])
home = os.path.expanduser("~")
n = 0
for d, _, fs in os.walk(root):
    for f in fs:
        if f != "metrics.json":
            continue
        p = os.path.join(d, f)
        m = json.load(open(p))
        for k, v in m.get("args", {}).items():
            if isinstance(v, str):
                v = v.replace(work + os.sep, "").replace(work, ".").replace(home, "~")
                if k == "data_dir":
                    v = "data/data2c"
                m["args"][k] = v
        json.dump(m, open(p, "w"), indent=1)
        n += 1
print(f"cleaned paths in {n} metrics.json files")
EOF

# 6. image manifest (checksums, not images)
python "$REPO/make_manifest.py" --data-dir "$DATA_DIR" --out "$REPO/data/manifest.csv"

du -sh "$REPO/results" "$REPO/splits" "$REPO/data"
echo "done. Check with:  cd $REPO && git status"
