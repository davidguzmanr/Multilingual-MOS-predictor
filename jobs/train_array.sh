#!/bin/bash
#SBATCH --job-name=mmos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=16:00:00
#SBATCH --constraint=48gb|80gb
#SBATCH --requeue

# One training run per array task: line $SLURM_ARRAY_TASK_ID of $ROOT/grid.jsonl.
# Runs from the frozen code copy in $ROOT/code, fully offline, and resumes from last.pt after a preemption.
# Usage: sbatch --array=0-N --output=$ROOT/logs/%A_%a.out jobs/train_array.sh $ROOT
ROOT=$1
PY=/home/mila/g/guzmand/scratch/.conda/envs/Multilingual-MOS/bin/python
PACKED=$ROOT/data

echo "Job ${SLURM_JOB_ID} (array task ${SLURM_ARRAY_TASK_ID}) on $(hostname) at $(date), partition ${SLURM_JOB_PARTITION}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

export HF_HOME=/network/scratch/g/guzmand/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

# Local copy of the packed audio when the node offers a job-local disk; otherwise read it from scratch.
DATA=$PACKED
if [ -n "${SLURM_TMPDIR:-}" ] && cp -r "$PACKED" "$SLURM_TMPDIR/packed"; then DATA=$SLURM_TMPDIR/packed; fi
echo "data: $DATA"

cd "$ROOT/code" || exit 1
$PY -m mmos.train --grid "$ROOT/grid.jsonl" --index "$SLURM_ARRAY_TASK_ID" --out "$ROOT/runs" --data "$DATA"
echo "exit code $? at $(date)"
