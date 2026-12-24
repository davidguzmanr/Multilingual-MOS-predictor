# Cluster settings for Mila. Sourced by jobs/submit.sh and, from the frozen copy, by every job.
export MMOS_PYTHON=/home/mila/g/guzmand/scratch/.conda/envs/Multilingual-MOS/bin/python
export MMOS_DATA=/network/scratch/g/guzmand/datasets/mos/packed
export MMOS_ROOT=/network/scratch/g/guzmand/checkpoints/multilingual-mos-predictor/2026-12-23
export HF_HOME=/network/scratch/g/guzmand/huggingface
# Worker chains, "<number of jobs>|<sbatch options>" (see jobs/submit.sh). L40S cards only (48 GB; WavLM-Large and
# w2v-BERT 2.0 need up to 35 GB). main allows a user 2 GPUs for up to 5 days, unkillable 1 GPU for up to 2 days;
# neither is preempted. 3 x 5 days and 7 x 2 days cover the two weeks the cluster cannot be reached.
MMOS_WORKER_CHAINS=(
    "3|--partition=main --gres=gpu:l40s:1 --time=5-00:00:00"
    "3|--partition=main --gres=gpu:l40s:1 --time=5-00:00:00"
    "7|--partition=unkillable --gres=gpu:l40s:1 --time=2-00:00:00"
)
