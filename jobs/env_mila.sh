# Cluster settings for Mila. Sourced by jobs/submit.sh and, from the frozen copy, by every job.
export MMOS_PYTHON=/home/mila/g/guzmand/scratch/.conda/envs/Multilingual-MOS/bin/python
export MMOS_DATA=/network/scratch/g/guzmand/datasets/mos/packed
export MMOS_ROOT=/network/scratch/g/guzmand/checkpoints/multilingual-mos-predictor/2026-12-23
export HF_HOME=/network/scratch/g/guzmand/huggingface
# sbatch options: GPU jobs need 48 GB of GPU memory or more (WavLM-Large and w2v-BERT 2.0 use 35-39 GB)
MMOS_SBATCH_GPU="--partition=main,unkillable,long --constraint=48gb|80gb"
MMOS_SBATCH_CPU="--partition=unkillable-cpu,main-cpu,long-cpu"
