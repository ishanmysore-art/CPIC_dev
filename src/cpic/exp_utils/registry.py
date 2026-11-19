"""
One code path from a session name to preprocessed, split arrays, with an on-disk cache.

Every Nov 23 experiment gets its data through ``get_session`` so that splits and train-only
preprocessing cannot drift between scripts, and so that ~50 sessions x many runs do not
re-walk HDF5/NWB files every time.

Session names
    sabes  : "indy_20160627_01", "loco_20170210_03" (file stem of the Zenodo .mat)
    perich : "sub-C_ses-CO-20160406" (file stem of the DANDI NWB, minus "_behavior+ecephys")

Locations (environment variables, each optional)
    CPIC_SABES_DIR   default <repo>/data/real_data/M1  (NERSC: $SCRATCH/cpic-data/real_data/M1)
    CPIC_PERICH_DIR  default <repo>/data/dandi/000688  (NERSC: $SCRATCH/cpic-data/dandi/000688)
    CPIC_CACHE_DIR   default <repo>/.cpic_cache        (NERSC: $SCRATCH/cpic-cache)

Cache key = sha256 of (registry version, session name, source file size, PrepConfig), plus the
Perich loader version for Perich sessions. Change any preprocessing choice and the key changes;
bump CACHE_VERSION when shared loader code changes (PERICH_LOADER_VERSION for the NWB reader).
Behavior arrays are cached alongside but never used by preprocessing.
"""

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path

import numpy as np

from cpic.exp_utils.data_util import load_sabes_session
from cpic.exp_utils.perich import PERICH_LOADER_VERSION, load_perich_session
from cpic.exp_utils.sessions import SessionPreprocessor, chronological_splits, prepare_session

CACHE_VERSION = 1
REPO_ROOT = Path(__file__).resolve().parents[3]
SABES_RE = re.compile(r"^(indy|loco)_(\d{8})_(\d{2})$")
PERICH_RE = re.compile(r"^sub-([A-Z])_ses-([A-Z]+)-(\d{8})$")
KINEMATIC_KEYS = ("cursor_pos", "target_pos", "finger_pos")
# Loader bookkeeping kept with the cached session (audit only; never used by preprocessing).
RAW_INFO_KEYS = ("n_spikes_outside", "n_spike_rows", "clock_gaps_s", "longest_silent_run_s",
                 "n_units_region", "electrode_location", "n_trials", "trial_cover_fraction")


@dataclass(frozen=True)
class SessionInfo:
    name: str
    dataset: str      # "sabes" | "perich"
    subject: str      # "indy", "loco", "C", "M", "T", "J"
    date: date
    task: str         # "RTT" for Sabes (random target), "CO"/"RT" for Perich

    @property
    def day_key(self):
        """Sessions recorded on the same day by the same subject share a day_key."""
        return f"{self.dataset}:{self.subject}:{self.date.isoformat()}"


def parse_session_name(name):
    m = SABES_RE.match(name)
    if m:
        return SessionInfo(name, "sabes", m.group(1), datetime.strptime(m.group(2), "%Y%m%d").date(), "RTT")
    m = PERICH_RE.match(name)
    if m:
        return SessionInfo(name, "perich", m.group(1), datetime.strptime(m.group(3), "%Y%m%d").date(), m.group(2))
    raise ValueError(f"Unrecognized session name: {name!r}")


def sabes_dir():
    return Path(os.environ.get("CPIC_SABES_DIR", REPO_ROOT / "data" / "real_data" / "M1"))


def perich_dir():
    return Path(os.environ.get("CPIC_PERICH_DIR", REPO_ROOT / "data" / "dandi" / "000688"))


def cache_dir():
    return Path(os.environ.get("CPIC_CACHE_DIR", REPO_ROOT / ".cpic_cache"))


def session_path(name):
    info = parse_session_name(name)
    if info.dataset == "sabes":
        return sabes_dir() / f"{name}.mat"
    return perich_dir() / f"sub-{info.subject}" / f"{name}_behavior+ecephys.nwb"


def available_sessions(dataset=None, subject=None, include_lockbox=False):
    """
    Names of sessions whose files exist locally, sorted by (dataset, subject, date, name).
    Lockbox sessions are excluded unless ``include_lockbox`` (they still cannot be loaded
    without CPIC_LOCKBOX_UNLOCKED=1).
    """
    names = []
    if dataset in (None, "sabes") and sabes_dir().exists():
        names += [p.stem for p in sabes_dir().glob("*.mat") if SABES_RE.match(p.stem)]
    if dataset in (None, "perich") and perich_dir().exists():
        names += [p.name.replace("_behavior+ecephys.nwb", "") for p in perich_dir().glob("sub-*/*.nwb")]
    infos = [parse_session_name(n) for n in names]
    if subject is not None:
        infos = [i for i in infos if i.subject == subject]
    roles = session_roles()
    if roles and not include_lockbox:
        infos = [i for i in infos if i.name not in roles["indy"]["lockbox"]]
    return [i.name for i in sorted(infos, key=lambda i: (i.dataset, i.subject, i.date, i.name))]


@dataclass(frozen=True)
class PrepConfig:
    """
    Every choice that changes the arrays a model sees. Defaults = the Nov 9 protocol.

    ``fixed_coordinates=True`` keeps every channel of ``region`` (no rate filter), so the
    electrode representation has the same columns in every session of an array; channels
    silent in a session are exactly zero after centering (mean imputation in a known
    coordinate). With False, the train-split rate filter (``min_rate_hz``) applies.
    """
    representation: str = "electrode"          # "electrode" | "unit"
    region: str = "M1"
    bin_width_s: float = 0.05
    fractions: tuple = (0.7, 0.1, 0.2)
    gap: int = 30
    fixed_coordinates: bool = True
    min_rate_hz: float = 0.5
    sqrt: bool = True
    drift_window_s: float = 30.0
    center: bool = True

    def __post_init__(self):
        if self.representation not in ("electrode", "unit"):
            raise ValueError(f"Unknown representation {self.representation!r}")
        if self.fixed_coordinates and self.representation != "electrode":
            raise ValueError("fixed_coordinates only applies to the electrode representation")

    def key_dict(self):
        d = asdict(self)
        d["fractions"] = list(self.fractions)
        return d


def load_raw(name, cfg):
    """Raw counts + identities + kinematics for one session (no preprocessing)."""
    info = parse_session_name(name)
    path = session_path(name)
    if not path.exists():
        raise FileNotFoundError(f"{name}: expected {path}")
    if info.dataset == "sabes":
        return load_sabes_session(str(path), bin_width_s=cfg.bin_width_s, region=cfg.region,
                                  representation=cfg.representation)
    return load_perich_session(str(path), bin_width_s=cfg.bin_width_s, region=cfg.region,
                               representation=cfg.representation)


def preprocess(raw, cfg):
    splits = chronological_splits(len(raw["counts"]), fractions=cfg.fractions, gap=cfg.gap)
    pre = SessionPreprocessor(bin_width_s=cfg.bin_width_s,
                              min_rate_hz=None if cfg.fixed_coordinates else cfg.min_rate_hz,
                              sqrt=cfg.sqrt, drift_window_s=cfg.drift_window_s, center=cfg.center)
    prepared = prepare_session(raw, splits, pre)
    train_counts = raw["counts"][splits.segment("train")]
    prepared["train_rate_hz"] = train_counts.sum(axis=0) / (len(train_counts) * cfg.bin_width_s)
    return prepared


def cache_key(name, cfg):
    path = session_path(name)
    payload = {"version": CACHE_VERSION, "name": name, "size": path.stat().st_size if path.exists() else None,
               "cfg": cfg.key_dict()}
    if parse_session_name(name).dataset == "perich":  # Sabes keys (and caches) stay unchanged
        payload["perich_loader"] = PERICH_LOADER_VERSION
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def _save(path, session):
    arrays = {f"X_{s}": session["X"][s] for s in ("train", "val", "test")}
    for s in ("train", "val", "test"):
        for k, v in session["Y"][s].items():
            arrays[f"Y_{s}_{k}"] = v
    arrays.update({"col_channel": session["columns"]["channel"], "col_unit": session["columns"]["unit"],
                   "keep": session["preprocessor"]["keep"], "mean": session["preprocessor"]["mean"],
                   "train_rate_hz": session["train_rate_hz"]})
    meta = {k: session[k] for k in ("name", "dataset", "subject", "date", "task", "duration_s",
                                    "n_bins", "chan_names", "cfg")}
    meta["splits"] = session["splits"].as_dict()
    meta["preprocessor"] = {k: v for k, v in session["preprocessor"].items() if k not in ("keep", "mean")}
    meta["raw_info"] = session.get("raw_info", {})
    # A per-process temp name + atomic rename: concurrent jobs filling the same cache entry
    # each write their own file, and whichever rename lands last leaves an identical result.
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp, meta=np.array(json.dumps(meta)), **arrays)
    os.replace(tmp, path)


def _load(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        session = {k: meta[k] for k in ("name", "dataset", "subject", "date", "task", "duration_s",
                                        "n_bins", "chan_names", "cfg")}
        session["X"] = {s: z[f"X_{s}"] for s in ("train", "val", "test")}
        session["Y"] = {s: {k: z[f"Y_{s}_{k}"] for k in KINEMATIC_KEYS if f"Y_{s}_{k}" in z}
                        for s in ("train", "val", "test")}
        session["columns"] = {"channel": z["col_channel"], "unit": z["col_unit"]}
        session["preprocessor"] = {**meta["preprocessor"], "keep": z["keep"], "mean": z["mean"]}
        session["train_rate_hz"] = z["train_rate_hz"]
        session["raw_info"] = meta.get("raw_info", {})  # absent in caches written before WS4
        s = meta["splits"]
        session["splits"] = chronological_splits(meta["n_bins"], fractions=tuple(meta["cfg"]["fractions"]),
                                                 gap=s["gap"])
    return session


ROLES_PATH = REPO_ROOT / "experiments" / "nov23" / "session_roles.json"


def session_roles():
    """The committed dev / lockbox / replication assignment (experiments/nov23/lockbox.py)."""
    return json.loads(ROLES_PATH.read_text()) if ROLES_PATH.exists() else None


class LockboxError(PermissionError):
    pass


def lockbox_guard(name):
    """Refuse to load a lockbox session unless CPIC_LOCKBOX_UNLOCKED=1 (Nov 21 evaluation only)."""
    roles = session_roles()
    if roles and name in roles["indy"]["lockbox"] and os.environ.get("CPIC_LOCKBOX_UNLOCKED") != "1":
        raise LockboxError(f"{name} is a lockbox session; it may only be loaded for the final "
                           f"evaluation with CPIC_LOCKBOX_UNLOCKED=1")


def to_plain(obj):
    """numpy scalars / arrays -> JSON-serializable Python values (for the cache metadata)."""
    if isinstance(obj, dict):
        return {k: to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [to_plain(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def get_session(name, cfg=PrepConfig(), use_cache=True):
    """
    Preprocessed session: {"X": {split: float32 (n, d)}, "Y": {split: {kinematic: raw array}},
    "columns": {"channel", "unit"}, "chan_names", "splits", "preprocessor", "train_rate_hz",
    "name", "dataset", "subject", "date", "task", "duration_s", "n_bins", "cfg", "raw_info"}.

    X columns follow ``columns`` order; for the fixed-coordinate electrode representation that
    order is the file's channel order restricted to ``cfg.region``.
    """
    info = parse_session_name(name)
    lockbox_guard(name)
    path = cache_dir() / f"{name}_{cfg.representation}_{cache_key(name, cfg)}.npz"
    if use_cache and path.exists():
        return _load(path)
    raw = load_raw(name, cfg)
    session = preprocess(raw, cfg)
    session.update({"name": name, "dataset": info.dataset, "subject": info.subject,
                    "date": info.date.isoformat(), "task": info.task,
                    "duration_s": float(raw["duration_s"]), "n_bins": int(len(raw["counts"])),
                    "chan_names": list(raw["chan_names"]), "cfg": cfg.key_dict(),
                    "raw_info": to_plain({k: raw[k] for k in RAW_INFO_KEYS if k in raw})})
    if use_cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        _save(path, session)
    return session


def column_names(session):
    """Channel name of every X column (electrode identity across sessions of one array)."""
    return [session["chan_names"][c] for c in session["columns"]["channel"]]
