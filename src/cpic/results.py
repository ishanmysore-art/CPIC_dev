"""
One JSON schema for every Nov 23 result, so summaries and figures never guess at structure.

A record is:
    schema_version, experiment, run_id, created_utc,
    git {commit, dirty}, host, versions {python, torch, numpy},
    config      : everything needed to rerun (model cfg, PrepConfig, arm, seed, ...)
    sessions    : {"source": [...names], "target": [...names]} or similar
    splits      : split ranges per session (from Splits.as_dict)
    timings     : seconds per phase
    metrics     : the numbers; nested dicts allowed
    extra       : anything else (histories, diagnostics)

Write with ``write_record`` (exclusive create: an existing result is never overwritten) and read
with ``load_records``. numpy scalars/arrays are converted; NaN is written as JSON NaN, as before.
"""

import json
import platform
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1
REQUIRED = ("schema_version", "experiment", "run_id", "created_utc", "git", "config", "metrics")
REPO_ROOT = Path(__file__).resolve().parents[2]


def git_state(repo=REPO_ROOT):
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo,
                                    capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def versions():
    out = {"python": platform.python_version(), "numpy": np.__version__}
    try:
        import torch
        out["torch"] = torch.__version__
    except ImportError:
        out["torch"] = None
    return out


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "as_dict"):
        return to_jsonable(obj.as_dict())
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return obj


def make_record(experiment, run_id, config, metrics, sessions=None, splits=None, timings=None, extra=None):
    """``run_id`` must be unique within ``experiment``; it becomes the file name."""
    if not run_id or "/" in run_id:
        raise ValueError(f"run_id must be a non-empty file-name-safe string, got {run_id!r}")
    return to_jsonable({
        "schema_version": SCHEMA_VERSION, "experiment": experiment, "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(), "host": socket.gethostname(), "versions": versions(),
        "config": config, "sessions": sessions or {}, "splits": splits or {},
        "timings": timings or {}, "metrics": metrics, "extra": extra or {},
    })


def validate(record):
    missing = [k for k in REQUIRED if k not in record]
    if missing:
        raise ValueError(f"record is missing {missing}")
    if record["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"schema_version {record['schema_version']} != {SCHEMA_VERSION}")
    return record


def record_path(out_dir, experiment, run_id):
    return Path(out_dir) / experiment / f"{run_id}.json"


def write_record(record, out_dir):
    """Write to <out_dir>/<experiment>/<run_id>.json; refuses to overwrite."""
    validate(record)
    path = record_path(out_dir, record["experiment"], record["run_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x") as f:
        json.dump(record, f, indent=1)
    return path


def result_exists(out_dir, experiment, run_id):
    return record_path(out_dir, experiment, run_id).exists()


def load_records(out_dir, experiment=None):
    """
    Every result record under ``out_dir`` (optionally one experiment). JSON files that are not
    records at all (no ``schema_version`` key, e.g. a selection or summary file written next to
    the records) are skipped; a file that claims to be a record but is malformed still raises.
    """
    root = Path(out_dir)
    paths = sorted((root / experiment).glob("*.json") if experiment else root.glob("*/*.json"))
    records = []
    for p in paths:
        data = json.loads(p.read_text())
        if isinstance(data, dict) and "schema_version" in data:
            records.append(validate(data))
    return records
