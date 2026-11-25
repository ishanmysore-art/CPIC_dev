"""
WS2c: pooled linear controls for WS2's multi-session scaling result.

Binding rules: experiments/nov23/PREREG.md, "Amendment, Wed Nov 25, 2026: WS2c pooled linear
controls". Design note: experiments/nov23/ws2c/DESIGN.md.

Question: WS2 showed zero-shot transfer to unseen sessions rises with the number K of pooled
source sessions. Does that gain need the CPIC objective, or does any pooled linear map (or a
decoder fit on more days) gain as much?

Arms (each replaces only the representation; sessions, subsets, seeds, preprocessing and the
frozen pooled decoder are WS2's, imported from ws2_scaling.py):
    pca_pooled  PCA (d 32) on the concatenated source train splits
    dca_pooled  the exact DCA projection WS2's fit_pooled uses as CPIC's initialization
                (seed_everything(seed), then DCA_init on the list of source train arrays)
    raw_pooled  the 96 electrodes, no representation

The CPIC numbers are WS2's existing zero-shot records; WS2 is not rerun.

    uv run --extra dca python experiments/nov23/ws2c_linear_pooled.py run --k all --subset 0 --seed 0
    uv run python experiments/nov23/ws2c_linear_pooled.py summarize results/nov23
    python experiments/nov23/ws2c_linear_pooled.py make-commands scripts/nersc
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import ws2_scaling as ws2  # noqa: E402  (also puts experiments/cross_session on the path)
from cpic.multisession import BENCHMARK, seed_everything  # noqa: E402
from cpic.results import load_records, make_record, result_exists, write_record  # noqa: E402
from transfer_common import score_decoders  # noqa: E402

EXPERIMENT = "ws2c_linear_pooled"
ARMS = ("pca_pooled", "dca_pooled", "raw_pooled")
SEEDS = ws2.SEEDS
READOUTS = ws2.READOUTS
PRIMARY, SECONDARY = ws2.PRIMARY, ws2.SECONDARY
MIN_POSITIVE = 6  # of 7 evaluation sessions, mirrors WS2's gap rule (amendment item 3)


def dca_projection(X_train_list, seed, cfg=BENCHMARK):
    """
    The projection WS2's fit_pooled computes as CPIC's initialization, by the same calls in the
    same order: seed_everything(seed), then DCA_init on the list of source train arrays.
    """
    from cpic.utils.helpers import DCA_init
    seed_everything(seed)
    V = DCA_init([np.asarray(X) for X in X_train_list], T=cfg["T"], d=cfg["ydim"],
                 n_init=cfg["n_init_dca"])
    return np.asarray(V, dtype=np.float64)


def build_representations(X_train_list, seed, cfg=BENCHMARK, arms=ARMS):
    """{arm: function X -> latents}, fit on source neural train data only."""
    reps = {}
    if "pca_pooled" in arms:
        reps["pca_pooled"] = ws2.fit_pca(np.concatenate([np.asarray(X) for X in X_train_list]))
    if "dca_pooled" in arms:
        V = dca_projection(X_train_list, seed, cfg)
        reps["dca_pooled"] = lambda X, V=V: np.asarray(X, np.float64) @ V
    if "raw_pooled" in arms:
        reps["raw_pooled"] = lambda X: np.asarray(X, np.float64)
    return reps


def run_id(k, subset, seed):
    return ws2.run_id(k, subset, seed)


def run_one(k, subset, seed, *, out_dir, cfg=BENCHMARK, split=None, prep=ws2.PREP, arms=ARMS):
    """Fit every pooled linear arm for one (K, subset, seed) and score it on every evaluation session."""
    split = ws2.load_split() if split is None else split
    rid = run_id(k, subset, seed)
    if result_exists(out_dir, EXPERIMENT, rid):
        print(f"[skip] {rid}: record exists", flush=True)
        return None
    timings = {}
    t0 = time.perf_counter()
    names = ws2.source_names(split, k, subset)
    sources, reference, excluded = ws2.load_sessions(names, prep)
    targets, _, excluded_eval = ws2.load_sessions(split["evaluation"], prep, reference=reference)
    excluded.update(excluded_eval)
    timings["load_s"] = time.perf_counter() - t0
    if not sources:
        raise RuntimeError("no usable source sessions")

    X_src = {n: ws2.neural(s) for n, s in sources.items()}
    t0 = time.perf_counter()
    reps = build_representations([X_src[n]["train"] for n in sources], seed, cfg, arms)
    timings["fit_representations_s"] = time.perf_counter() - t0

    # Behavior enters only here, after every representation is fixed.
    Y_src = {n: ws2.session_targets(sources[n]) for n in sources}
    X_tgt = {n: ws2.neural(t) for n, t in targets.items()}
    Y_tgt = {n: ws2.session_targets(t) for n, t in targets.items()}
    source_metrics, target_metrics = {n: {} for n in sources}, {n: {} for n in targets}
    for arm, f in reps.items():
        t0 = time.perf_counter()
        Z_src = {n: {s: f(X_src[n][s]) for s in ws2.SEGMENTS} for n in sources}
        decoders = ws2.fit_pooled_decoders([Z_src[n]["train"] for n in sources],
                                           [{r: Y_src[n][r]["train"] for r in READOUTS} for n in sources])
        for n in sources:
            source_metrics[n][arm] = {"frozen_pooled_decoder_test": score_decoders(
                decoders, Z_src[n]["test"], {r: Y_src[n][r]["test"] for r in READOUTS})}
        for n in targets:
            target_metrics[n][arm] = {"frozen_pooled_decoder": score_decoders(
                decoders, f(X_tgt[n]["test"]), {r: Y_tgt[n][r]["test"] for r in READOUTS})}
        timings[f"{arm}_s"] = time.perf_counter() - t0
        zs = np.mean([target_metrics[n][arm]["frozen_pooled_decoder"][PRIMARY]["r2_mean"] for n in targets])
        print(f"{rid} {arm}: mean zero-shot velocity R² over {len(targets)} sessions {zs:+.3f}", flush=True)

    config = {"k": ws2.k_label(k), "k_numeric": ws2.k_numeric(k, split), "subset": int(subset),
              "seed": int(seed), "variant": "standard", "arms": list(reps),
              "pca_dim": ws2.PCA_DIM, "dca": {"T": cfg["T"], "d": cfg["ydim"], "n_init": cfg["n_init_dca"],
                                               "matches": "ws2 fit_pooled initialization"},
              "prep": prep.key_dict(), "split_seed": split.get("seed")}
    metrics = {"sources": source_metrics, "targets": target_metrics, "primary_readout": PRIMARY,
               "excluded_sessions": excluded}
    record = make_record(EXPERIMENT, rid, config, metrics,
                         sessions={"source": list(sources), "target": list(targets)},
                         splits={n: s["splits"] for n, s in {**sources, **targets}.items()},
                         timings=timings)
    path = write_record(record, out_dir)
    print(f"{rid} -> {path}", flush=True)
    return path


# --------------------------------------------------------------------------------------------
# Summary (PREREG WS2c amendment, items 3-4)
# --------------------------------------------------------------------------------------------

def arm_getter(arm, readout):
    return lambda t: t[arm]["frozen_pooled_decoder"][readout]["r2_mean"]


def delta_table(a, b):
    return {k: {s: a[k][s] - b[k][s] for s in a[k] if s in b.get(k, {})} for k in a if k in b}


def sign_test_p(n_pos, n):
    from scipy.stats import binomtest
    return float(binomtest(n_pos, n, 0.5).pvalue) if n else float("nan")


def p1(cpic, base, split):
    """CPIC - baseline at K = all, per evaluation session; supported iff > 0 in >= 6 of 7."""
    sessions = list(split["evaluation"])
    complete = all(s in cpic.get("all", {}) and s in base.get("all", {}) for s in sessions)
    deltas = {s: cpic["all"][s] - base["all"][s] for s in sessions
              if s in cpic.get("all", {}) and s in base.get("all", {})}
    n_pos = int(sum(d > 0 for d in deltas.values()))
    return {"delta": deltas, "n_positive": n_pos, "n_sessions": len(deltas),
            "mean_delta": float(np.mean(list(deltas.values()))) if deltas else float("nan"),
            "sign_test_p": sign_test_p(n_pos, len(deltas)), "min_positive_required": MIN_POSITIVE,
            "complete": complete, "verdict": (n_pos >= MIN_POSITIVE) if complete else None}


def summarize_records(cpic_records, linear_records, split, n_perm=ws2.N_PERMUTATIONS):
    out = {}
    for readout in (PRIMARY, SECONDARY):
        cpic = ws2.cell_means(cpic_records, lambda t, r=readout: ws2.zero_shot_r2(t, r))
        block = {"cpic_mean_by_k": {k: float(np.mean(list(v.values()))) for k, v in cpic.items()},
                 "arms": {}}
        for arm in ARMS:
            base = ws2.cell_means(linear_records, arm_getter(arm, readout))
            if not base:
                continue
            delta = delta_table(cpic, base)
            order = ws2.k_order_of(base, split)
            d_order = ws2.k_order_of(delta, split)
            block["arms"][arm] = {
                "mean_by_k": {k: float(np.mean(list(v.values()))) for k, v in base.items()},
                "by_k": base,
                "P1_k_all": p1(cpic, base, split),
                "S1_curve": ws2.blocked_spearman(base, order, [ws2.k_numeric(k, split) for k in order], n_perm),
                "S2_delta_vs_k": ws2.blocked_spearman(delta, d_order, [ws2.k_numeric(k, split) for k in d_order], n_perm),
                "delta_mean_by_k": {k: float(np.mean(list(v.values()))) for k, v in delta.items()},
            }
        out[readout] = block
    return out


def print_summary(summary, split):
    order = [ws2.k_label(k) for k in split["k_values"]]
    for readout, block in summary.items():
        role = "PRIMARY" if readout == PRIMARY else "secondary"
        print(f"\n=== {readout} ({role}): zero-shot frozen-pooled-decoder R², mean over evaluation sessions")
        print(f"{'arm':12s}" + "".join(f"{k:>9s}" for k in order))
        rows = [("cpic", block["cpic_mean_by_k"])] + [(a, v["mean_by_k"]) for a, v in block["arms"].items()]
        for name, m in rows:
            print(f"{name:12s}" + "".join(f"{m[k]:+9.3f}" if k in m else f"{'-':>9s}" for k in order))
        for arm, v in block["arms"].items():
            p = v["P1_k_all"]
            print(f"P1 cpic - {arm} at K=all: {p['n_positive']}/{p['n_sessions']} positive, mean "
                  f"{p['mean_delta']:+.4f}, sign p {p['sign_test_p']:.3g} -> "
                  f"{'n/a (incomplete)' if p['verdict'] is None else ('SUPPORTED' if p['verdict'] else 'not supported')}"
                  f" | S1 rho {v['S1_curve']['rho']:+.2f} (p {v['S1_curve']['p']:.3g})"
                  f" | S2 delta-vs-K rho {v['S2_delta_vs_k']['rho']:+.2f} (p {v['S2_delta_vs_k']['p']:.3g})")


def summarize(results_dir, split=None, json_out=None):
    import json
    from cpic.results import to_jsonable
    split = ws2.load_split() if split is None else split
    cpic_records = load_records(results_dir, ws2.EXPERIMENT)
    linear_records = load_records(results_dir, EXPERIMENT)
    summary = summarize_records(cpic_records, linear_records, split)
    print_summary(summary, split)
    path = Path(json_out) if json_out else Path(results_dir) / f"{EXPERIMENT}_summary.json"
    path.write_text(json.dumps(to_jsonable(summary), indent=1))
    print(f"\nwrote {path}")
    return summary


# --------------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------------

UV = "uv run --extra dca python experiments/nov23/ws2c_linear_pooled.py run"


def nersc_commands(split, out="results/nov23"):
    return [f"{UV} --k {k} --subset {subset} --seed {seed} --out {out}"
            for k in [ws2.k_label(k) for k in split["k_values"]]
            for subset in range(len(split["subsets"][k]))
            for seed in SEEDS]


def write_commands(directory, split=None):
    split = ws2.load_split() if split is None else split
    lines = nersc_commands(split)
    path = Path(directory) / f"{EXPERIMENT}_commands.txt"
    path.write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} commands to {path}")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="fit the pooled linear arms for one (K, subset, seed)")
    r.add_argument("--k", required=True)
    r.add_argument("--subset", type=int, default=0)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", default=str(REPO_ROOT / "results" / "nov23"))
    s = sub.add_parser("summarize", help="PREREG WS2c rules")
    s.add_argument("results_dir")
    s.add_argument("--json", default=None)
    m = sub.add_parser("make-commands")
    m.add_argument("directory")
    args = parser.parse_args(argv)
    if args.command == "run":
        run_one(ws2.k_label(args.k), args.subset, args.seed, out_dir=args.out)
    elif args.command == "summarize":
        summarize(args.results_dir, json_out=args.json)
    else:
        write_commands(args.directory)


if __name__ == "__main__":
    main()
