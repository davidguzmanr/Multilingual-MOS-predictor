#!/bin/bash
#SBATCH --job-name=mmos-probe
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --constraint=48gb|80gb
#SBATCH --requeue

# Frozen-encoder probe (ridge regression on every layer of every encoder, unseen-language folds). Skips encoders
# that are already done. Usage: sbatch --output=$ROOT/logs/probe_%j.out jobs/probe.sh $ROOT
ROOT=$1
echo "Job ${SLURM_JOB_ID} on $(hostname) at $(date)"
export HF_HOME=/network/scratch/g/guzmand/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
cd "$ROOT/code" || exit 1
/home/mila/g/guzmand/scratch/.conda/envs/Multilingual-MOS/bin/python -m mmos.probe --out "$ROOT/probe" --data "$ROOT/data"
echo "exit code $? at $(date)"
