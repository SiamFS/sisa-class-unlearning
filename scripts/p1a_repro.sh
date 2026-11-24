#!/usr/bin/env bash
# P1A: reproduce the paper's Model 4 (gate NOT retrained) with the ORIGINAL code at commit f8b5c9f on the M5 Pro.
# Patches ONLY: device -> mps (+ torch seed 0, the original sets none) and NUM_SHARDS / NUM_SLICES_PER_SHARD.
# Each config runs in its own copy work/p1a_<K>x<R>/ (outputs go to its projects/); stages are marked done so a
# re-run after a PAUSE resumes at the next unfinished stage (a stage interrupted mid-way restarts from its beginning).
# Usage: scripts/p1a_repro.sh 2 5 dog [solo]
set -euo pipefail
K=${1:-2}; R=${2:-5}; CLS=${3:-dog}; TAG=${4:-}  # TAG: separate copy, e.g. "solo" for a timing rerun alone on the GPU
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/work/repro_f8b5c9f"; DST="$ROOT/work/p1a_${K}x${R}${TAG:+_$TAG}"
PY="$ROOT/.venv/bin/python"; LOG="$ROOT/logs/p1a_${K}x${R}${TAG:+_$TAG}"
export PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p "$DST"
if [ ! -f "$DST/.patched" ]; then
  rsync -a --exclude .git "$SRC/" "$DST/"
  sed -i '' "s/^DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')/DEVICE = torch.device('mps' if torch.backends.mps.is_available() else 'cpu'); torch.manual_seed(0); torch.mps.manual_seed(0)/" \
    "$DST/training/create_model.py"
  grep -q "DEVICE = torch.device('mps'" "$DST/training/create_model.py"
  sed -i '' -E "s/^NUM_SHARDS = [0-9]+/NUM_SHARDS = $K/; s/^NUM_SLICES_PER_SHARD = [0-9]+/NUM_SLICES_PER_SHARD = $R/" "$DST/config.py"
  for d in data_processing training unlearning .; do ln -sfn "$ROOT/data" "$DST/$d/data"; done
  touch "$DST/.patched"
fi
stage() {  # name, subdir, command...
  local name=$1 sub=$2; shift 2
  [ -f "$DST/.done_$name" ] && return 0
  [ -f "$ROOT/results/PAUSE" ] && { echo "PAUSE before $name"; exit 0; }
  echo "$(date +%H:%M:%S) START $name"; local t0=$(date +%s)
  (cd "$DST/$sub" && "$PY" "$@") > "$LOG.$name.log" 2>&1
  echo "$(( $(date +%s) - t0 ))" > "$DST/.done_$name"
  echo "$(date +%H:%M:%S) END $name ($(cat "$DST/.done_$name") s)"
}
stage data data_processing entry_data_processing.py
stage train training entry_training.py
ln -sfn "$DST/training/training.txt" "$DST/unlearning/training.txt"  # unlearning parses the training log from its cwd
stage unlearn unlearning sisa_unlearning.py --class-name "$CLS"
echo "P1A ${K}x${R} done; outputs in $DST/projects and $LOG.*.log"
