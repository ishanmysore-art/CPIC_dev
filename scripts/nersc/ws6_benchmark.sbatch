#!/bin/bash
#SBATCH --job-name=cpic-ws6-bench
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --account=m2043_g
#SBATCH --output=/global/homes/i/imysore/CPIC_dev/logs/%x-%j.out
#SBATCH --error=/global/homes/i/imysore/CPIC_dev/logs/%x-%j.err

# WS6 before/after benchmark on one A100, m1_scaling_benchmark config (indy_20160627_01,
# T=4, ydim=32, hidden 256, B=512, 10 epochs, DCA init n_init=5).
# Arms, all seed 0, run back-to-back on the same GPU:
#   critic microbench (concat vs factorized; fp32, then TF32)
#   legacy         original code paths                           (the "before")
#   ws6            factorized critic + vectorized batches         (exact; the "after")
#   ws6-gpu-noise  ws6 + noise sampled on the GPU                 (NOT bit-reproducible vs legacy RNG)
#   ws6 --tf32     ws6 + TF32 matmuls                             (NOT exact; report only)
#   legacy, ws6 on CPU                                            (should both print I_pred ~2.18142)
# Submit from the repo root on the ws6-exact-speedups branch:
#   mkdir -p ~/CPIC_dev/logs && sbatch scripts/nersc/ws6_benchmark.sbatch
# Then:
#   PYTHONPATH=src uv run python experiments/nov23/ws6_benchmark.py --summarize results/ws6

set -euo pipefail
export UV_CACHE_DIR=$SCRATCH/uv-cache
cd /global/homes/i/imysore/CPIC_dev
git rev-parse --abbrev-ref HEAD && git rev-parse --short HEAD
nvidia-smi --query-gpu=name,memory.total --format=csv

OUT=results/ws6
run() { env PYTHONPATH=src uv run python experiments/nov23/ws6_benchmark.py --out "$OUT" --quiet "$@"; }

run --critic-microbench --device cuda
run --critic-microbench --device cuda --tf32
run --impl legacy        --device cuda
run --impl ws6           --device cuda
run --impl ws6-gpu-noise --device cuda
run --impl ws6           --device cuda --tf32
run --impl legacy        --device cpu
run --impl ws6           --device cpu

env PYTHONPATH=src uv run python experiments/nov23/ws6_benchmark.py --summarize "$OUT"
