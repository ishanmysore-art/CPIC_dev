"""
WS0: draw the Indy lockbox from session NAMES ONLY (dates), before any new session is loaded.

Rules (pre-registered in experiments/nov23/PREREG.md):
  * Candidates: Indy sessions not already used on Nov 9 (the source + 8 targets are "seen").
  * Sessions from the same day are drawn together (a day is the unit), so a lockbox day never
    has a same-day twin in the dev pool.
  * Candidate days, sorted by date, are cut into N_STRATA contiguous strata; one day is drawn
    per stratum with a fixed seed, which spreads the lockbox over the recording period.
  * Everything else is the dev pool. Loco and Perich-Miller are not lockboxed: they are
    replication / initial-findings datasets with their own pre-registered analyses.

The output (session_roles.json) is committed; rerunning must reproduce it exactly.

    python experiments/nov23/lockbox.py            # writes experiments/nov23/session_roles.json
    python experiments/nov23/lockbox.py --check    # verifies the committed file is reproducible
"""

import argparse
import json
from pathlib import Path

import numpy as np

SEED = 20261116
N_STRATA = 8

# All 37 Indy sessions in Zenodo record 3854034 (from the record's file list, 2026-11-16).
INDY_SESSIONS = [
    "indy_20160407_02", "indy_20160411_01", "indy_20160411_02", "indy_20160418_01",
    "indy_20160419_01", "indy_20160420_01", "indy_20160426_01", "indy_20160622_01",
    "indy_20160624_03", "indy_20160627_01", "indy_20160630_01", "indy_20160915_01",
    "indy_20160916_01", "indy_20160921_01", "indy_20160927_04", "indy_20160927_06",
    "indy_20160930_02", "indy_20160930_05", "indy_20161005_06", "indy_20161006_02",
    "indy_20161007_02", "indy_20161011_03", "indy_20161013_03", "indy_20161014_04",
    "indy_20161017_02", "indy_20161024_03", "indy_20161025_04", "indy_20161026_03",
    "indy_20161027_03", "indy_20161206_02", "indy_20161207_02", "indy_20161212_02",
    "indy_20161220_02", "indy_20170123_02", "indy_20170124_01", "indy_20170127_03",
    "indy_20170131_02",
]
LOCO_SESSIONS = [
    "loco_20170210_03", "loco_20170213_02", "loco_20170214_02", "loco_20170215_02",
    "loco_20170216_02", "loco_20170217_02", "loco_20170227_04", "loco_20170228_02",
    "loco_20170301_05", "loco_20170302_02",
]
NOV9_SOURCE = "indy_20160627_01"
NOV9_TARGETS = ["indy_20160419_01", "indy_20160622_01", "indy_20160624_03", "indy_20160630_01",
                "indy_20160915_01", "indy_20161006_02", "indy_20161212_02", "indy_20170131_02"]
OUT = Path(__file__).with_name("session_roles.json")


def day(name):
    return name.split("_")[1]


def draw():
    seen = {NOV9_SOURCE, *NOV9_TARGETS}
    seen_days = {day(n) for n in seen}
    candidate_days = sorted({day(n) for n in INDY_SESSIONS if day(n) not in seen_days})
    rng = np.random.default_rng(SEED)
    strata = np.array_split(np.asarray(candidate_days), N_STRATA)
    lockbox_days = sorted(str(rng.choice(stratum)) for stratum in strata)
    lockbox = [n for n in INDY_SESSIONS if day(n) in lockbox_days]
    dev = [n for n in INDY_SESSIONS if n not in lockbox]
    return {
        "seed": SEED, "n_strata": N_STRATA,
        "strata": [list(map(str, s)) for s in strata],
        "lockbox_days": lockbox_days,
        "indy": {"nov9_source": NOV9_SOURCE, "nov9_targets": NOV9_TARGETS,
                 "dev": dev, "lockbox": lockbox},
        "loco": {"replication": LOCO_SESSIONS},
        "rule": "Lockbox sessions are evaluated once, Sat Nov 21, with the frozen final recipe. "
                "No lockbox file may be loaded before then (enforced by cpic.exp_utils.registry.get_session; set CPIC_LOCKBOX_UNLOCKED=1 only for the Nov 21 evaluation).",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    roles = draw()
    if args.check:
        committed = json.loads(OUT.read_text())
        assert committed == roles, "session_roles.json does not match the seeded draw"
        print("session_roles.json reproduces")
        return
    OUT.write_text(json.dumps(roles, indent=1) + "\n")
    print(f"lockbox ({len(roles['indy']['lockbox'])} sessions on {len(roles['lockbox_days'])} days): "
          f"{roles['indy']['lockbox']}")
    print(f"dev pool: {len(roles['indy']['dev'])} Indy sessions -> {OUT}")


if __name__ == "__main__":
    main()
