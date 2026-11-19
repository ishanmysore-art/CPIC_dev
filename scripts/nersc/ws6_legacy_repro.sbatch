#!/bin/bash
#SBATCH --job-name=cpic-ws6-legacy-repro
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:45:00
#SBATCH --account=m2043_g
#SBATCH --output=/global/homes/i/imysore/CPIC_dev/logs/%x-%j.out
#SBATCH --error=/global/homes/i/imysore/CPIC_dev/logs/%x-%j.err

# Rerun the UNMODIFIED legacy benchmark script on the ws6-exact-speedups branch and
# compare with the recorded legacy result (I_pred 2.18142; R^2 .31076/.32278/.27369).
# Same command as scripts/nersc/legacy_repro.sbatch, but run from a fresh scratch
# directory so its result file does not collide with the earlier run's
# res/m1_scaling_benchmark/result_*_seed0_traindrop000_fixed.pkl (the script refuses
# to overwrite). The config's device is cpu, exactly as in the original reproduction.
# Submit from the repo root:  sbatch scripts/nersc/ws6_legacy_repro.sbatch

set -euo pipefail
export UV_CACHE_DIR=$SCRATCH/uv-cache
REPO=/global/homes/i/imysore/CPIC_dev
RUN=$SCRATCH/ws6_legacy_repro_${SLURM_JOB_ID}
mkdir -p "$RUN/config"
cp "$REPO/experiments/real_data_experiments/config/config_m1_scaling_benchmark.ini" "$RUN/config/"
cd "$RUN"
git -C "$REPO" rev-parse --abbrev-ref HEAD && git -C "$REPO" rev-parse --short HEAD
grep -n '^device' config/config_m1_scaling_benchmark.ini

cd "$REPO" && env PYTHONPATH=src uv run --project "$REPO" python - <<'PY'
from cpic.models import ConcatCritic
from cpic.utils import data
print("ConcatCritic.factorized =", ConcatCritic.factorized, "| VECTORIZED_BATCHES =", data.VECTORIZED_BATCHES)
PY
cd "$RUN"

env PYTHONPATH=$REPO/src \
uv run --project "$REPO" python "$REPO/experiments/real_data_experiments/real_data_experiment_standard.py" \
  --config m1_scaling_benchmark \
  --fixed-epochs \
  --seed 0

env PYTHONPATH=$REPO/src uv run --project "$REPO" python - <<'PY'
import glob, pickle
path, = glob.glob("res/m1_scaling_benchmark/*_seed0_*fixed.pkl")
r = pickle.load(open(path, "rb"))
print(path)
print(f"I_pred {r['mi'][0, 0, 1]:.5f}   (legacy 2.18142)")
print("R2", " ".join(f"{v:.5f}" for v in r["r2"][0, :, 0]), "  (legacy 0.31076 0.32278 0.27369)")
PY
