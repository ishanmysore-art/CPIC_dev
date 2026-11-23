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
            split=None, prep=ws2.PREP):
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
                                                      100 + i)
        timings.update({f"{name}/{k}": v for k, v in t.items()})
        zs = target_metrics[name]["zero_shot"]["frozen_pooled_decoder"][ws2.PRIMARY]["r2_mean"]
        print(f"  LOCKBOX {name}: zero-shot velocity R² {zs:+.3f}", flush=True)

    config = {"k": "all", "subset": 0, "seed": int(seed), "variant": "standard", "model_path": str(model_path),
              "factorized_critic": True, "source_run_id": source_rid, "prep": prep.key_dict(),
              "lockbox_roles_seed": json.loads(ROLES_PATH.read_text())["seed"]}
    record = make_record(EXPERIMENT, rid, config,
                         {"targets": target_metrics, "excluded_sessions": excluded,
                          "primary_readout": ws2.PRIMARY},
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
    return out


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
              f"refined {s['lockbox']['refined'].get(name, float('nan')):+.3f}")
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
