"""
WS2: fix the evaluation sessions and the source subsets from session NAMES ONLY, before any
WS2 model is trained (pre-registered in PREREG.md, amendment of Wed Nov 18).

  * Pool: the 28 Indy dev sessions (session_roles.json); the lockbox is untouched.
  * Evaluation set: N_EVAL_STRATA date-stratified days (same-day sessions together), drawn with
    a fixed seed. These sessions are never used as pretraining sources.
  * Source pool: every other dev session.
  * For each K in K_VALUES and subset index s < N_SUBSETS: split the date-sorted source pool into
    K contiguous strata and draw one session per stratum (seeded), which spreads every subset
    over the recording period. K = "all" uses the whole source pool (one subset).

    python experiments/nov23/ws2_split.py          # writes experiments/nov23/ws2_split.json
    python experiments/nov23/ws2_split.py --check  # verifies the committed file reproduces
"""

import argparse
import json
from pathlib import Path

import numpy as np

SEED = 20261118
N_EVAL_STRATA = 6
K_VALUES = [1, 2, 4, 8, 16]
N_SUBSETS = 3
HERE = Path(__file__).parent
OUT = HERE / "ws2_split.json"


def day(name):
    return name.split("_")[1]


def draw():
    roles = json.loads((HERE / "session_roles.json").read_text())
    dev = sorted(roles["indy"]["dev"], key=lambda n: (day(n), n))
    rng = np.random.default_rng(SEED)
    days = sorted({day(n) for n in dev})
    eval_days = sorted(str(rng.choice(stratum)) for stratum in np.array_split(np.asarray(days), N_EVAL_STRATA))
    evaluation = [n for n in dev if day(n) in eval_days]
    sources = [n for n in dev if n not in evaluation]
    subsets = {}
    for k in K_VALUES:
        subsets[str(k)] = []
        for _ in range(N_SUBSETS):
            strata = np.array_split(np.asarray(sources), k)
            subsets[str(k)].append(sorted(str(rng.choice(stratum)) for stratum in strata))
    subsets["all"] = [list(sources)]
    return {"seed": SEED, "evaluation": evaluation, "source_pool": sources,
            "k_values": K_VALUES + ["all"], "subsets": subsets}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    split = draw()
    if args.check:
        assert json.loads(OUT.read_text()) == split, "ws2_split.json does not match the seeded draw"
        print("ws2_split.json reproduces")
        return
    OUT.write_text(json.dumps(split, indent=1) + "\n")
    print(f"evaluation ({len(split['evaluation'])}): {split['evaluation']}")
    print(f"source pool: {len(split['source_pool'])} sessions")
    for k, subs in split["subsets"].items():
        print(f"  K={k}: " + " | ".join(",".join(s[5:13] for s in sub) for sub in subs)[:160])


if __name__ == "__main__":
    main()
