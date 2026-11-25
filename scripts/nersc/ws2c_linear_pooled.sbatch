#!/bin/bash
#SBATCH --job-name=ws2c-linear
#SBATCH --constraint=cpu
#SBATCH --qos=debug
#SBATCH --nodes=1
#SBATCH --time=00:30:00
#SBATCH --account=m2043
#SBATCH --output=/global/homes/i/imysore/CPIC_dev/logs/%x-%j.out
#SBATCH --error=/global/homes/i/imysore/CPIC_dev/logs/%x-%j.err

# WS2c pooled linear controls (PREREG amendment Wed Nov 25). CPU only: PCA, DCA (= CPIC's WS2
# initialization) and raw electrodes with WS2's frozen pooled decoder. 48 commands, 16 at a time
# with 8 threads each on one 128-core CPU node. Records are never overwritten, so a resubmission
# only runs what is missing.
export UV_CACHE_DIR=$SCRATCH/uv-cache
export CPIC_SABES_DIR=${CPIC_SABES_DIR:-$SCRATCH/cpic-data/real_data/M1}
export CPIC_CACHE_DIR=${CPIC_CACHE_DIR:-$SCRATCH/cpic-cache}
export PYTHONPATH=src
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
cd /global/homes/i/imysore/CPIC_dev
mkdir -p logs/ws2c-linear
uv sync -q --extra dca   # once, so 16 parallel `uv run`s do not race to sync the environment

grep -v '^#' scripts/nersc/ws2c_linear_pooled_commands.txt | grep -v '^$' | nl -nrz -w3 | \
  xargs -P 16 -L 1 bash -c 'n=$0; shift; echo "$*" > logs/ws2c-linear/cmd$n.log; "$@" >> logs/ws2c-linear/cmd$n.log 2>&1'
