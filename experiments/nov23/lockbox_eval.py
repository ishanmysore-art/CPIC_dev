"""
The one-time lockbox evaluation (PREREG §0.3 and the Nov 18 WS2 amendment, item 1).

What it does
  * Takes the three frozen WS2 K="all" models (subset 0, seeds 0-2) already trained and saved by
    ``ws2_scaling.py run`` (it NEVER trains: a missing model is an error, because the lockbox
    may only see the frozen final recipe).
  * Refits the pooled frozen decoders exactly as ``ws2_scaling.run_one`` does (deterministic
    given the model and the source sessions).
  * Evaluates every lockbox session with ``ws2_scaling.evaluate_target``: zero-shot, the four
    critic-refinement arms, few-shot decoding, pooled-critic bound.
  * Writes one record per seed (experiment "ws2_lockbox"). Existing records are never
    overwritten, so the evaluation cannot be silently repeated.
  * Method-freeze amendment (PREREG, Thu Nov 26):
      - the seed-0 record also scores the pooled linear comparisons (pooled PCA and pooled raw
        electrodes, WS2c's code, fit once on the 21 sources; they are deterministic);
      - every record flags a "degenerate test segment" (test/train cursor-velocity SD < 0.5),
        which is left out of the sign counts and reported;
      - the summary applies the amendment's rules L1-L3 (>= ceil(0.75 n) of n valid sessions,
        exact two-sided sign test).

Guards (both required):
  * environment variable CPIC_LOCKBOX_UNLOCKED=1 (the registry refuses lockbox sessions without it)
  * command-line flag --i-confirm-final-recipe-is-frozen

    CPIC_LOCKBOX_UNLOCKED=1 PYTHONPATH=src python experiments/nov23/lockbox_eval.py run \
        --seed 0 --device cuda --out results/nov23 --i-confirm-final-recipe-is-frozen
    PYTHONPATH=src python experiments/nov23/lockbox_eval.py summarize --out results/nov23

The summary reports, per lockbox session (seeds averaged): zero-shot and refined frozen-decoder
velocity R² (primary readout), the refinement gain and its sign count, and the few-shot curve;
next to the same K="all" numbers on the dev evaluation sessions, so the generalization gap
from dev to lockbox is visible. Nothing here is a new hypothesis test: the lockbox confirms
(or fails to confirm) the dev-set result with sessions no decision ever saw.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ws2_scaling as ws2  # noqa: E402  (also puts experiments/cross_session on sys.path)

from cpic.evaluation import encode  # noqa: E402
from cpic.results import load_records, make_record, result_exists, write_record  # noqa: E402

EXPERIMENT = "ws2_lockbox"
CONFIRM_FLAG = "--i-confirm-final-recipe-is-frozen"
ROLES_PATH = HERE / "session_roles.json"
LINEAR_ARMS = ("pca_pooled", "raw_pooled")   # freeze amendment §2 (the user's choice after WS2c)
LINEAR_SEED = 0                              # deterministic arms: fit and scored once, in this seed's record
DEGENERATE_SD_RATIO = 0.5                    # freeze amendment §3
CONTROLS = ("refine_random", "refine_fresh", "refine_pretrained_shuffled")
FRACTION = 0.75                              # freeze amendment §4: m = ceil(0.75 n)


def velocity_sd_ratio(session):
    """SD(test cursor velocity) / SD(train cursor velocity): readout validity only (amendment §3)."""
    v = ws2.session_targets(session)[ws2.PRIMARY]
    return float(np.std(v["test"]) / np.std(v["train"]))


def linear_target_metrics(sources, targets, X_src):
    """Freeze amendment §2: pooled PCA and pooled raw electrodes with WS2's frozen pooled decoder."""
    import ws2c_linear_pooled as ws2c
    reps = ws2c.build_representations([X_src[n]["train"] for n in sources], LINEAR_SEED, arms=LINEAR_ARMS)
    # Behavior enters only here, after every representation is fixed.
    Y_src = {n: ws2.session_targets(sources[n]) for n in sources}
    out = {n: {} for n in targets}
    for arm, f in reps.items():
        decoders = ws2.fit_pooled_decoders([f(X_src[n]["train"]) for n in sources],
                                           [{r: Y_src[n][r]["train"] for r in ws2.READOUTS} for n in sources])
        for n, t in targets.items():
            Y = ws2.session_targets(t)
            out[n][arm] = {"frozen_pooled_decoder": ws2c.score_decoders(
                decoders, f(ws2.neural(t)["test"]), {r: Y[r]["test"] for r in ws2.READOUTS})}
    return out


class LockboxNotUnlocked(PermissionError):
    pass


def lockbox_sessions():
    return json.loads(ROLES_PATH.read_text())["indy"]["lockbox"]


def check_unlocked(confirmed):
    if os.environ.get("CPIC_LOCKBOX_UNLOCKED") != "1":
        raise LockboxNotUnlocked("set CPIC_LOCKBOX_UNLOCKED=1 for the one-time lockbox evaluation")
    if not confirmed:
        raise LockboxNotUnlocked(f"pass {CONFIRM_FLAG} to confirm the final recipe is frozen")


def run_one(seed, *, out_dir, model_dir=None, device="cpu", cfg=ws2.BENCHMARK, confirmed=False,
            split=None, prep=ws2.PREP, fewshot_minutes=ws2.FEWSHOT_MINUTES):
    check_unlocked(confirmed)
    split = ws2.load_split() if split is None else split
    source_rid = ws2.run_id("all", 0, seed)
    rid = f"lockbox_{source_rid}"
    if result_exists(out_dir, EXPERIMENT, rid):
        print(f"[skip] {rid}: record exists (the lockbox is evaluated once)", flush=True)
        return None
    model_dir = Path(model_dir) if model_dir is not None else ws2.default_model_dir()
    model_path = model_dir / ws2.EXPERIMENT / f"{source_rid}.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} missing: train K='all' with ws2_scaling.py first; "
                                f"the lockbox never trains")

    from cpic.models import use_factorized_critic
    use_factorized_critic(True)  # same critic path as every WS2 arm
    timings = {}
    t0 = time.perf_counter()
    names = ws2.source_names(split, "all", 0)
    sources, reference, excluded = ws2.load_sessions(names, prep)
    targets, _, excluded_box = ws2.load_sessions(lockbox_sessions(), prep, reference=reference)
    excluded.update(excluded_box)
    timings["load_s"] = time.perf_counter() - t0

    X_src = {n: ws2.neural(s) for n, s in sources.items()}
    meta = {"run_id": source_rid, "sources": list(sources), "seed": int(seed), "variant": "standard",
            "max_steps": None, "use_dca": True, "cfg": dict(cfg)}
    pooled, info, train_timing = ws2.train_or_load([X_src[n]["train"] for n in sources], device, seed,
                                                   cfg, True, "standard", None, model_path, meta)
    if not train_timing.get("reloaded"):
        raise RuntimeError("lockbox evaluation trained a model; this must never happen")

    t0 = time.perf_counter()
    Z_src = {n: encode(pooled, X_src[n]["train"]) for n in sources}
    Y_src = {n: ws2.session_targets(sources[n]) for n in sources}
    decoders = ws2.fit_pooled_decoders([Z_src[n] for n in sources],
                                       [{r: Y_src[n][r]["train"] for r in ws2.READOUTS} for n in sources])
    timings["decoders_s"] = time.perf_counter() - t0

    target_metrics = {}
    for i, name in enumerate(lockbox_sessions()):
        if name not in targets:
            continue
        target_metrics[name], t = ws2.evaluate_target(pooled, decoders, targets[name], cfg, seed, device,
                                                      100 + i, fewshot_minutes=fewshot_minutes)
        timings.update({f"{name}/{k}": v for k, v in t.items()})
        zs = target_metrics[name]["zero_shot"]["frozen_pooled_decoder"][ws2.PRIMARY]["r2_mean"]
        print(f"  LOCKBOX {name}: zero-shot velocity R² {zs:+.3f}", flush=True)

    validity = {}
    for name in target_metrics:
        r = velocity_sd_ratio(targets[name])
        validity[name] = {"velocity_sd_ratio": r, "degenerate_test_segment": bool(r < DEGENERATE_SD_RATIO)}

    linear_arms = []
    if int(seed) == LINEAR_SEED:
        t0 = time.perf_counter()
        linear = linear_target_metrics(sources, {n: targets[n] for n in target_metrics}, X_src)
        for name, arms in linear.items():
            target_metrics[name].update(arms)
        linear_arms = list(LINEAR_ARMS)
        timings["linear_arms_s"] = time.perf_counter() - t0

    config = {"k": "all", "subset": 0, "seed": int(seed), "variant": "standard", "model_path": str(model_path),
              "factorized_critic": True, "source_run_id": source_rid, "prep": prep.key_dict(),
              "lockbox_roles_seed": json.loads(ROLES_PATH.read_text())["seed"],
              "linear_arms": linear_arms, "degenerate_sd_ratio": DEGENERATE_SD_RATIO}
    record = make_record(EXPERIMENT, rid, config,
                         {"targets": target_metrics, "excluded_sessions": excluded,
                          "validity": validity, "primary_readout": ws2.PRIMARY},
                         sessions={"source": list(sources), "target": list(target_metrics)},
                         splits={n: s["splits"] for n, s in targets.items()}, timings=timings)
    path = write_record(record, out_dir)
    print(f"{rid} -> {path}", flush=True)
    return path


def per_session(records, getter):
    """{session: seed-mean} for a getter(target_metrics) -> float."""
    values = {}
    for rec in records:
        for name, t in rec["metrics"]["targets"].items():
            values.setdefault(name, []).append(getter(t))
    return {n: float(np.mean(v)) for n, v in values.items()}


def summarize_lockbox(box_records, dev_records):
    zs = lambda t: ws2.zero_shot_r2(t)          # noqa: E731
    rf = lambda t: ws2.refined_r2(t)            # noqa: E731
    out = {"lockbox": {"zero_shot": per_session(box_records, zs), "refined": per_session(box_records, rf)}}
    dev_all = [r for r in dev_records if r["config"]["k"] == "all" and r["config"]["variant"] == "standard"]
    out["dev_k_all"] = {"zero_shot": per_session(dev_all, zs), "refined": per_session(dev_all, rf)}
    for part in ("lockbox", "dev_k_all"):
        z, r = out[part]["zero_shot"], out[part]["refined"]
        gains = {n: r[n] - z[n] for n in z if n in r}
        out[part]["refinement_gain"] = gains
        out[part]["n_gain_positive"] = int(sum(g > 0 for g in gains.values()))
        out[part]["n_sessions"] = len(gains)
        out[part]["mean_zero_shot"] = float(np.mean(list(z.values()))) if z else float("nan")
        out[part]["mean_refined"] = float(np.mean(list(r.values()))) if r else float("nan")
    out["few_shot_lockbox"] = ws2.fewshot_table(box_records)
    out["rules"] = freeze_rules(box_records)
    return out


# --------------------------------------------------------------------------------------------
# Freeze amendment §4: decision rules L1-L3
# --------------------------------------------------------------------------------------------

def arm_r2(records, arm, readout):
    """{session: seed-mean R²} of one arm, over the records that contain it."""
    values = {}
    for rec in records:
        for name, t in rec["metrics"]["targets"].items():
            if arm in t:
                values.setdefault(name, []).append(t[arm]["frozen_pooled_decoder"][readout]["r2_mean"])
    return {n: float(np.mean(v)) for n, v in values.items()}


def degenerate_sessions(records):
    flags = {}
    for rec in records:
        for name, v in rec["metrics"].get("validity", {}).items():
            flags[name] = flags.get(name, False) or bool(v["degenerate_test_segment"])
    return flags


def sign_count(deltas):
    from scipy.stats import binomtest
    n = len(deltas)
    pos = int(sum(d > 0 for d in deltas.values()))
    m = int(np.ceil(FRACTION * n))
    return {"n_positive": pos, "n_sessions": n, "min_positive_required": m,
            "mean_delta": float(np.mean(list(deltas.values()))) if n else float("nan"),
            "sign_test_p": float(binomtest(pos, n, 0.5).pvalue) if n else float("nan"),
            "verdict": (pos >= m) if n else None}


def sign_rule(deltas, degenerate):
    """The amendment's rule on valid sessions; the count with every session is printed alongside."""
    valid = {s: d for s, d in deltas.items() if not degenerate.get(s, False)}
    on_valid = sign_count(valid)
    return {"delta": deltas, "valid_sessions": on_valid, "all_sessions": sign_count(deltas),
            "excluded_degenerate": sorted(set(deltas) - set(valid)), "verdict": on_valid["verdict"]}


def freeze_rules(records):
    degenerate = degenerate_sessions(records)
    out = {"degenerate": degenerate,
           "velocity_sd_ratio": {n: v["velocity_sd_ratio"] for rec in records
                                 for n, v in rec["metrics"].get("validity", {}).items()}}
    for readout in (ws2.PRIMARY, ws2.SECONDARY):
        zs = arm_r2(records, "zero_shot", readout)
        refined = arm_r2(records, "refine_pretrained", readout)
        rules = {"L1_zero_shot_positive": sign_rule(zs, degenerate),
                 "L2_refined_vs_zero_shot": sign_rule({n: refined[n] - zs[n] for n in zs if n in refined},
                                                      degenerate)}
        for c in CONTROLS:
            ctrl = arm_r2(records, c, readout)
            rules[f"L2_refined_vs_{c}"] = sign_rule({n: refined[n] - ctrl[n] for n in refined if n in ctrl},
                                                    degenerate)
        for b in LINEAR_ARMS:
            base = arm_r2(records, b, readout)
            if base:
                rules[f"L3_cpic_vs_{b}"] = sign_rule({n: zs[n] - base[n] for n in zs if n in base}, degenerate)
                rules[f"L3_cpic_vs_{b}"]["mean_baseline"] = float(np.mean(list(base.values())))
        out[readout] = rules
    return out


def print_rules(rules):
    flagged = [n for n, f in rules["degenerate"].items() if f]
    print(f"degenerate test segments (velocity SD ratio < {DEGENERATE_SD_RATIO}): {flagged or 'none'}")
    for readout in (ws2.PRIMARY, ws2.SECONDARY):
        role = "PRIMARY" if readout == ws2.PRIMARY else "secondary, no verdict"
        print(f"\n## {readout} ({role})")
        for name, r in rules[readout].items():
            v, a = r["valid_sessions"], r["all_sessions"]
            verdict = "n/a" if v["verdict"] is None else ("SUPPORTED" if v["verdict"] else "not supported")
            print(f"{name}: {v['n_positive']}/{v['n_sessions']} positive (need {v['min_positive_required']}), "
                  f"mean {v['mean_delta']:+.4f}, sign p {v['sign_test_p']:.3g} -> {verdict}"
                  f" | all sessions: {a['n_positive']}/{a['n_sessions']}")


def summarize(out_dir):
    box = load_records(out_dir, EXPERIMENT)
    if not box:
        print(f"no lockbox records in {out_dir}/{EXPERIMENT}")
        return None
    dev = load_records(out_dir, ws2.EXPERIMENT) if (Path(out_dir) / ws2.EXPERIMENT).exists() else []
    s = summarize_lockbox(box, dev)
    print(f"Lockbox ({len(box)} seed record(s)); primary readout: frozen-decoder {ws2.PRIMARY} R²")
    for part, label in (("dev_k_all", "dev evaluation sessions, K=all"), ("lockbox", "LOCKBOX, K=all")):
        p = s[part]
        print(f"  {label}: zero-shot {p['mean_zero_shot']:+.3f}, refined {p['mean_refined']:+.3f}, "
              f"refinement gain > 0 in {p['n_gain_positive']}/{p['n_sessions']} sessions")
    for name in sorted(s["lockbox"]["zero_shot"]):
        print(f"    {name}: zero-shot {s['lockbox']['zero_shot'][name]:+.3f}  "
              f"refined {s['lockbox']['refined'].get(name, float('nan')):+.3f}  "
              f"velocity SD ratio {s['rules']['velocity_sd_ratio'].get(name, float('nan')):.2f}")
    print_rules(s["rules"])
    path = Path(out_dir) / EXPERIMENT / "lockbox_summary.json"
    path.write_text(json.dumps(s, indent=1))
    print(f"-> {path}")
    return s


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--device", default="cuda")
    r.add_argument("--out", default="results/nov23")
    r.add_argument("--model-dir", default=None)
    r.add_argument(CONFIRM_FLAG, dest="confirmed", action="store_true")
    s = sub.add_parser("summarize")
    s.add_argument("--out", default="results/nov23")
    args = parser.parse_args(argv)
    if args.command == "run":
        from cpic.utils.helpers import resolve_device
        run_one(args.seed, out_dir=args.out, model_dir=args.model_dir, device=resolve_device(args.device),
                confirmed=args.confirmed)
    else:
        summarize(args.out)


if __name__ == "__main__":
    main()
