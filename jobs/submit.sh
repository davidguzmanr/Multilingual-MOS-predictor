#!/bin/bash
# Freeze the code and data, write the grid, and submit the training array, the sweeper that retries unfinished
# runs, and the frozen-encoder probe.
# Usage, from the repository root:   bash jobs/submit.sh [jobs/env_<cluster>.sh] [ROOT]
set -euo pipefail
ENV_FILE=${1:-jobs/env_mila.sh}
source "$ENV_FILE"
ROOT=${2:-$MMOS_ROOT}
if [ -e "$ROOT/grid.jsonl" ]; then echo "$ROOT already holds a submitted sweep; choose another ROOT"; exit 1; fi
mkdir -p "$ROOT/logs" "$ROOT/runs" "$ROOT/code"
cp -r mmos jobs scripts "$ROOT/code/"
cp "$ENV_FILE" "$ROOT/code/jobs/cluster.env"
cp -r "$MMOS_DATA" "$ROOT/data"   # the sweep trains on this frozen copy of the data
$MMOS_PYTHON scripts/make_grid.py "$ROOT/grid.jsonl"
N=$(($(wc -l < "$ROOT/grid.jsonl") - 1))
JID=$(sbatch --parsable $MMOS_SBATCH_GPU --array="0-${N}%10" --output="$ROOT/logs/%A_%a.out" "$ROOT/code/jobs/train_array.sh" "$ROOT")
echo "training array: job $JID (tasks 0-$N)"
SID=$(sbatch --parsable $MMOS_SBATCH_CPU --dependency=afterany:"$JID" --output="$ROOT/logs/sweep_%j.out" "$ROOT/code/jobs/sweep.sh" "$ROOT" 1)
echo "sweeper: job $SID (starts when the array has ended)"
PID=$(sbatch --parsable $MMOS_SBATCH_GPU --output="$ROOT/logs/probe_%j.out" "$ROOT/code/jobs/probe.sh" "$ROOT")
echo "frozen-encoder probe: job $PID"
