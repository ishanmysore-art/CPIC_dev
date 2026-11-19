"""
WS0 inventory: one JSON per session describing what the data look like before any modeling.

For each session (electrode and unit representations, region M1 unless --region):
    duration, bins, channels in region, active electrodes (train rate >= 0.5 Hz),
    sorted units (non-empty, and >= 0.5 Hz on train), rate percentiles,
    cursor workspace statistics on the TRAIN split (audit only: flags task-layout shifts
    like Nov 9's Apr 19 / Jun 22 sessions), finger_pos dimensionality, channel prefixes,
    electrodes carrying the kept units, and the loader's recording bookkeeping (Perich:
    behavior-clock gaps, longest all-silent run, trial count and trial coverage).

Behavior is read here only to audit conventions; nothing here trains a model. Building the
inventory also fills the registry cache for both representations.

    PYTHONPATH=src python experiments/nov23/inventory.py --sessions indy_20160627_01 --out results/nov23/inventory
    PYTHONPATH=src python experiments/nov23/inventory.py --all sabes --out results/nov23/inventory
    PYTHONPATH=src python experiments/nov23/inventory.py --all perich --out results/nov23/inventory
    PYTHONPATH=src python experiments/nov23/inventory.py --summarize results/nov23/inventory
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from cpic.exp_utils.registry import PrepConfig, available_sessions, get_session, parse_session_name
from cpic.results import to_jsonable

WORKSPACE_REFERENCE = "indy_20160627_01"   # Nov 9 source session
WORKSPACE_SHIFT_MM = 15.0                  # heuristic flag, not a decision rule


def percentiles(x):
    x = np.asarray(x, dtype=float)
    return {f"p{q}": float(np.percentile(x, q)) for q in (5, 25, 50, 75, 95)} if x.size else {}


def inventory(name, region="M1"):
    elec = get_session(name, PrepConfig(representation="electrode", region=region))
    unit = get_session(name, PrepConfig(representation="unit", region=region, fixed_coordinates=False))
    unit_rates = unit["train_rate_hz"]               # rates of ALL non-empty sorted units (pre-filter)
    cursor = elec["Y"]["train"].get("cursor_pos")
    return {
        "name": name, **{k: elec[k] for k in ("dataset", "subject", "date", "task", "duration_s", "n_bins")},
        "region": region,
        "channel_prefixes": dict(Counter(n.split(" ")[0] for n in elec["chan_names"])),
        "electrodes": {"n_region": int(elec["X"]["train"].shape[1]),
                       "active_train_0p5hz": int((elec["train_rate_hz"] >= 0.5).sum()),
                       "silent_train": int((elec["train_rate_hz"] == 0).sum()),
                       "rate_hz": percentiles(elec["train_rate_hz"])},
        "units": {"n_nonempty_columns": int(len(unit_rates)),
                  "n_kept_train_0p5hz": int(unit["X"]["train"].shape[1]),
                  "n_electrodes_kept_units": int(len(np.unique(unit["columns"]["channel"]))),
                  "rate_hz": percentiles(unit_rates)},
        "recording": unit.get("raw_info", {}),
        "splits": elec["splits"].as_dict(),
        "behavior_audit": None if cursor is None else {
            "cursor_train_mean": cursor.mean(axis=0), "cursor_train_std": cursor.std(axis=0),
            "cursor_train_min": cursor.min(axis=0), "cursor_train_max": cursor.max(axis=0),
            "finger_pos_dims": (int(elec["Y"]["train"]["finger_pos"].shape[1])
                                if "finger_pos" in elec["Y"]["train"] else None)},
    }


def summarize(out_dir):
    rows = [json.loads(p.read_text()) for p in sorted(Path(out_dir).glob("*.json"))
            if p.name != "inventory_summary.json"]
    if not rows:
        print(f"no inventory files in {out_dir}")
        return
    ref = next((r for r in rows if r["name"] == WORKSPACE_REFERENCE), None)
    ref_mean = np.asarray(ref["behavior_audit"]["cursor_train_mean"][:2]) if ref and ref["behavior_audit"] else None
    print(f"{'session':<24}{'min':>6}{'elec':>6}{'act':>5}{'units':>7}{'kept':>6}  cursor mean (x,y)  flag")
    for r in sorted(rows, key=lambda r: (r["dataset"], r["subject"], r["date"], r["name"])):
        b = r["behavior_audit"]
        mean = np.asarray(b["cursor_train_mean"][:2]) if b else None
        shift = (float(np.linalg.norm(mean - ref_mean)) if mean is not None and ref_mean is not None
                 and r["subject"] == "indy" else None)
        r["workspace_shift_mm"] = shift
        r["workspace_shift_flag"] = shift is not None and shift > WORKSPACE_SHIFT_MM
        mean_txt = f"({mean[0]:6.1f},{mean[1]:6.1f})" if mean is not None else "      n/a      "
        print(f"{r['name']:<24}{r['duration_s'] / 60:6.1f}{r['electrodes']['n_region']:6d}"
              f"{r['electrodes']['active_train_0p5hz']:5d}{r['units']['n_nonempty_columns']:7d}"
              f"{r['units']['n_kept_train_0p5hz']:6d}  {mean_txt}  {'SHIFT' if r['workspace_shift_flag'] else ''}")
    (Path(out_dir) / "inventory_summary.json").write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} sessions -> {Path(out_dir) / 'inventory_summary.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sessions", nargs="*", default=[])
    parser.add_argument("--all", choices=["sabes", "perich"])
    parser.add_argument("--region", default="M1")
    parser.add_argument("--out", default="results/nov23/inventory")
    parser.add_argument("--summarize")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.summarize)
        return
    names = list(args.sessions) + (available_sessions(args.all) if args.all else [])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        parse_session_name(name)
        path = out / f"{name}.json"
        if path.exists():
            print(f"{name}: exists, skipping", flush=True)
            continue
        path.write_text(json.dumps(to_jsonable(inventory(name, args.region)), indent=1))
        print(f"{name}: done", flush=True)


if __name__ == "__main__":
    main()
