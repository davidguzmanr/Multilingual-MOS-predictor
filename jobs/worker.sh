#!/bin/bash
#SBATCH --job-name=mmos-worker
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --requeue

# A worker trains the runs of $ROOT/grid.jsonl one after another, in grid order, until none is left or its time
# limit ends. It claims each run through mmos.claim, so several workers share the grid without overlap, and a run
# cut short by a time limit or a node failure is picked up by the next worker and resumed from its last.pt.
# The whole grid needs only a handful of jobs in the queue, instead of one job per run.
# Runs from the frozen code and data in $ROOT, fully offline.
# Usage: see jobs/submit.sh (cluster-specific sbatch options come from jobs/env_<cluster>.sh)
ROOT=$1
source "$ROOT/code/jobs/cluster.env"   # python, HF cache and modules for this cluster (copied there by submit.sh)
ME=${MMOS_WORKER_ID:-${SLURM_JOB_ID:-local$$}}
echo "Worker $ME on $(hostname) at $(date), partition ${SLURM_JOB_PARTITION:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

# Local copy of the packed audio when the node offers a job-local disk; otherwise read it from $ROOT/data.
DATA=$ROOT/data
if [ -n "${SLURM_TMPDIR:-}" ] && cp -r "$ROOT/data" "$SLURM_TMPDIR/packed"; then DATA=$SLURM_TMPDIR/packed; fi
echo "data: $DATA"
cd "$ROOT/code" || exit 1

# The frozen-encoder probe runs once, in whichever worker starts first (about 20 minutes).
if [ ! -e "$ROOT/probe/DONE" ] && mkdir "$ROOT/probe.lock" 2> /dev/null; then
    echo "=== $(date) probe"
    $MMOS_PYTHON -m mmos.probe --out "$ROOT/probe" --data "$DATA" && touch "$ROOT/probe/DONE"
    rmdir "$ROOT/probe.lock"
fi

while true; do
    IDX=$($MMOS_PYTHON -m mmos.claim "$ROOT" "$ME")
    [ -n "$IDX" ] || break
    echo "=== $(date) run $IDX"
    $MMOS_PYTHON -m mmos.train --grid "$ROOT/grid.jsonl" --index "$IDX" --out "$ROOT/runs" --data "$DATA"
    RC=$?
    echo "=== $(date) run $IDX ended with exit code $RC"
    $MMOS_PYTHON -m mmos.claim "$ROOT" "$ME" --release "$IDX" "$RC"
done
echo "Worker $ME: no run left to claim at $(date)"
