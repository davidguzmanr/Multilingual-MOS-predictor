# Cluster settings for Trillium (Digital Research Alliance of Canada). TEMPLATE, NOT TESTED: check the module names,
# the account and the GPU request against the Trillium documentation before the first submission.
# Compute nodes have no internet access: run scripts/packed_data.py download on a login node first.
module load StdEnv/2023 python/3.11
source "$HOME/envs/mmos/bin/activate"
export MMOS_PYTHON=python
export MMOS_DATA=$SCRATCH/mos/packed
export MMOS_ROOT=$SCRATCH/multilingual-mos-predictor/sweep
export HF_HOME=$SCRATCH/huggingface
# GPU jobs need 48 GB of GPU memory or more (WavLM-Large and w2v-BERT 2.0 use 35-39 GB)
MMOS_SBATCH_GPU="--account=def-CHANGEME"
MMOS_SBATCH_CPU="--account=def-CHANGEME"
