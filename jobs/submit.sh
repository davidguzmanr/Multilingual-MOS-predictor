#!/bin/bash
# Freeze the code, write the grid, and submit the training array plus the sweeper that retries unfinished runs.
# Usage: bash jobs/submit.sh [ROOT]      (run from the repository root)
set -euo pipefail
ROOT=${1:-/network/scratch/g/guzmand/checkpoints/multilingual-mos-predictor/2026-12-23}
if [ -e "$ROOT/grid.jsonl" ]; then echo "$ROOT already holds a submitted sweep; choose another ROOT"; exit 1; fi
mkdir -p "$ROOT/logs" "$ROOT/runs" "$ROOT/code"
cp -r mmos jobs scripts "$ROOT/code/"
cp -r /network/scratch/g/guzmand/datasets/mos/packed "$ROOT/data"   # the sweep trains on this frozen copy of the data
/home/mila/g/guzmand/scratch/.conda/envs/Multilingual-MOS/bin/python scripts/make_grid.py "$ROOT/grid.jsonl"
N=$(($(wc -l < "$ROOT/grid.jsonl") - 1))
JID=$(sbatch --parsable --partition=main,unkillable,long --array="0-${N}%10" --output="$ROOT/logs/%A_%a.out" "$ROOT/code/jobs/train_array.sh" "$ROOT")
echo "training array: job $JID (tasks 0-$N)"
SID=$(sbatch --parsable --partition=unkillable-cpu,main-cpu,long-cpu --dependency=afterany:"$JID" --output="$ROOT/logs/sweep_%j.out" "$ROOT/code/jobs/sweep.sh" "$ROOT" 1)
echo "sweeper: job $SID (starts when the array has ended)"
PID=$(sbatch --parsable --partition=main,unkillable,long --output="$ROOT/logs/probe_%j.out" "$ROOT/code/jobs/probe.sh" "$ROOT")
echo "frozen-encoder probe: job $PID"
