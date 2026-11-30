#!/bin/bash
#SBATCH --job-name=nov23-figures
#SBATCH --constraint=cpu
#SBATCH --qos=debug
#SBATCH --nodes=1
#SBATCH --time=00:30:00
#SBATCH --account=m2043
#SBATCH --output=/global/homes/i/imysore/CPIC_dev/logs/%x-%j.out
#SBATCH --error=/global/homes/i/imysore/CPIC_dev/logs/%x-%j.err

# Renders every Nov 23 figure from the records in results/nov23 (and results/ws6), after the
# figure tests pass. Reads records only; never trains or evaluates anything.
export UV_CACHE_DIR=$SCRATCH/uv-cache
export PYTHONPATH=src
cd /global/homes/i/imysore/CPIC_dev
uv sync -q --extra dca
uv run --extra dca python -m pytest -q tests/test_nov23_figures.py tests/test_ws4_masking.py || { echo "figure tests failed"; exit 1; }
uv run --extra dca python experiments/nov23/figures.py --all --results results/nov23 --ws6 results/ws6 \
    --out results/nov23/figures
