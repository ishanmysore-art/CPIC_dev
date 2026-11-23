#!/bin/bash
# Run pytest for a CPIC checkout on a NERSC login node instead of the local machine.
#
#   scripts/remote_test.sh /absolute/path/to/CPIC_dev-checkout tests/test_a.py tests/test_b.py
#
# Needs a valid sshproxy key (~/.ssh/nersc, 24 h). Safety rules:
#   * the source must be given as an ABSOLUTE path and must be a CPIC checkout
#     (pyproject.toml with name = "cpic"), otherwise the script refuses;
#   * code is copied only into /pscratch/sd/i/imysore/cpic-ci/<checkout name>/ (never ~/CPIC_dev);
#   * data, results, logs, caches and virtual environments are never copied;
#   * one shared environment for all checkouts: /pscratch/sd/i/imysore/cpic-ci/.venv.
# Tests are short CPU runs, fine for a login node; anything heavy belongs in sbatch.
set -euo pipefail

SRC="${1:-}"
shift || true
if [[ -z "$SRC" || "$SRC" != /* ]]; then
  echo "usage: $0 /ABSOLUTE/path/to/checkout [pytest args...]" >&2; exit 2
fi
SRC="${SRC%/}"
if ! grep -q '^name = "cpic"' "$SRC/pyproject.toml" 2>/dev/null; then
  echo "refusing: $SRC is not a CPIC checkout (no pyproject.toml with name = \"cpic\")" >&2; exit 2
fi
NAME="$(basename "$SRC")"
REMOTE_ROOT="/pscratch/sd/i/imysore/cpic-ci"
DEST="$REMOTE_ROOT/$NAME"
HOST="imysore@perlmutter.nersc.gov"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR)

"${SSH[@]}" "$HOST" "mkdir -p '$DEST'" >/dev/null
rsync -a --delete -e "${SSH[*]}" \
  --exclude '.venv*' --exclude .cpic_cache --exclude .ws2_models --exclude results --exclude data \
  --exclude logs --exclude .claude --exclude __pycache__ --exclude .pytest_cache --exclude notes \
  --exclude research_reports --exclude '*.pdf' --exclude '.git' \
  "$SRC/" "$HOST:$DEST/"

ARGS="${*:-tests}"
"${SSH[@]}" "$HOST" "cd '$DEST' && export UV_CACHE_DIR=\$SCRATCH/uv-cache UV_PROJECT_ENVIRONMENT='$REMOTE_ROOT/.venv' && \
  uv sync -q --extra dev --extra dca --extra nwb 2>/dev/null && \
  env PYTHONPATH=src uv run --no-sync python -m pytest -q -p no:cacheprovider $ARGS" 2>&1 \
  | grep -v -E '^\*|NOTICE TO USERS|Lawrence Berkeley|contract|property of|authorized use|expectation|intercepted|to authorized|as well as|By using|recording,|of authorized|Unauthorized|disciplinary|this system you|conditions|stated in this|Login connection|Any or all|deprecated'
