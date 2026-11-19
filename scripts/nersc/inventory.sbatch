#!/bin/bash
#SBATCH --job-name=cpic-inventory
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --array=0-39
#SBATCH --account=m2043_g
#SBATCH --output=/global/homes/i/imysore/CPIC_dev/logs/%x-%A_%a.out
#SBATCH --error=/global/homes/i/imysore/CPIC_dev/logs/%x-%A_%a.err

# WS0 inventory: one array task per non-lockbox Sabes session (Indy dev pool + Loco), which also
# fills the registry cache ($CPIC_CACHE_DIR) for the electrode and unit representations.
# Submit after the download finishes:  sbatch scripts/nersc/inventory.sbatch
# Summarize:  PYTHONPATH=src uv run python experiments/nov23/inventory.py --summarize results/nov23/inventory

export UV_CACHE_DIR=$SCRATCH/uv-cache
export CPIC_SABES_DIR=$SCRATCH/cpic-data/real_data/M1
export CPIC_CACHE_DIR=$SCRATCH/cpic-cache
cd /global/homes/i/imysore/CPIC_dev

name=$(env PYTHONPATH=src uv run python -c "
from cpic.exp_utils.registry import available_sessions
names = available_sessions('sabes')
i = ${SLURM_ARRAY_TASK_ID}
print(names[i] if i < len(names) else '')")
if [ -z "$name" ]; then echo "task ${SLURM_ARRAY_TASK_ID}: no session"; exit 0; fi

env PYTHONPATH=src uv run python experiments/nov23/inventory.py --sessions "$name" --out results/nov23/inventory
