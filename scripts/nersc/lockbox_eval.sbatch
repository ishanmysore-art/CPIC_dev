#!/bin/bash
#SBATCH --job-name=lockbox-eval
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=04:00:00
#SBATCH --account=m2043_g
#SBATCH --output=/global/homes/i/imysore/CPIC_dev/logs/%x-%j.out
#SBATCH --error=/global/homes/i/imysore/CPIC_dev/logs/%x-%j.err

# THE ONE-TIME LOCKBOX EVALUATION (PREREG: method-freeze amendment, Thu Nov 26, 2026, step 3).
# Submit only after the user's explicit go-ahead. This is the only script that sets
# CPIC_LOCKBOX_UNLOCKED. Records are never overwritten, so a resubmission only runs seeds whose
# record is missing; it can never evaluate a seed twice.
#
# Seed 0 runs first, alone: it fills the preprocessing cache for the 9 lockbox sessions (so the
# parallel seeds never race to write it) and scores the pooled PCA / raw comparisons. Seeds 1 and
# 2 then share the GPU. The summary is written at the end.
export UV_CACHE_DIR=$SCRATCH/uv-cache
export CPIC_SABES_DIR=${CPIC_SABES_DIR:-$SCRATCH/cpic-data/real_data/M1}
export CPIC_CACHE_DIR=${CPIC_CACHE_DIR:-$SCRATCH/cpic-cache}
export PYTHONPATH=src
export OMP_NUM_THREADS=8
export CPIC_LOCKBOX_UNLOCKED=1
cd /global/homes/i/imysore/CPIC_dev
mkdir -p logs/lockbox-eval
uv sync -q --extra dca

RUN="uv run --extra dca python experiments/nov23/lockbox_eval.py run --device cuda --out results/nov23 --i-confirm-final-recipe-is-frozen"
$RUN --seed 0 > logs/lockbox-eval/seed0.log 2>&1 || { echo "seed 0 failed"; exit 1; }
pids=()
for seed in 1 2; do
  $RUN --seed $seed > logs/lockbox-eval/seed$seed.log 2>&1 & pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
uv run python experiments/nov23/lockbox_eval.py summarize --out results/nov23 > logs/lockbox-eval/summary.log 2>&1
exit $status
