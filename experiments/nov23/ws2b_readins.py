"""
WS2b: per-session read-ins with ONE shared critic (the LFADS "stitching" pattern), against
WS2's single shared read-in. (PREREG.md, amendment of Mon Nov 23: WS2b. Design and
rationale: experiments/nov23/ws2b/DESIGN.md.)

Arms
    (i)  shared read-in       the WS2 ``standard`` records at K = 4 and K = all, read unchanged
                              from <out>/ws2_scaling/ (never retrained here)
    (ii) per-session read-ins one linear read-in per source session, one shared critic
                              (cpic.multisession.fit_pooled_per_session): WS2's recipe in every
                              other respect (same seed, shared DCA init, batch schedule, steps)

One command = one (K, subset, seed) model of arm (ii), evaluated on all 7 WS2 evaluation
sessions. Its run_id equals the paired WS2 run's, so the two arms pair run by run.

A held-out session has no read-in of its own under (ii). It gets the MEAN of the source
read-ins (elementwise, unweighted; well defined because all act on the same 96 electrode
columns), and then exactly WS2's evaluation (ws2_scaling.evaluate_target):
    zero_shot                    the mean read-in, frozen
    refine_pretrained            read-in initialized at the mean read-in, refined on the
                                 target's unlabeled train split against the frozen shared critic
    refine_random / refine_fresh / refine_pretrained_shuffled   WS2's controls, same init
    few_shot, bound              as WS2, on the mean read-in
plus (secondary, zero-shot only)
    selected_source_readin       the source read-in with the highest frozen-shared-critic
                                 InfoNCE on the target's UNLABELED train split

Frozen decoders (behavior enters ONLY here, after the model is frozen): OLS on pooled source
train latents, each source session through ITS OWN read-in (ws2_scaling.fit_pooled_decoders).

    PYTHONPATH=src python experiments/nov23/ws2b_readins.py run --k all --subset 0 --seed 0
    PYTHONPATH=src python experiments/nov23/ws2b_readins.py summarize results/nov23
    PYTHONPATH=src python experiments/nov23/ws2b_readins.py make-commands scripts/nersc

Records: <out>/ws2b_readins/<run_id>.json (an existing record is skipped). Models:
<model-dir>/ws2b_readins/<run_id>.pt (default $SCRATCH/cpic-ws2-models), reused if a run is
resubmitted before its record exists. Summary: <out>/ws2b_readins_summary.json.
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ws2_scaling as ws2  # noqa: E402  (also puts experiments/cross_session on sys.path)

from cpic.evaluation import encode  # noqa: E402
from cpic.multisession import (BENCHMARK, fit_pooled_per_session, make_cpic,  # noqa: E402
                               with_encoder)
from cpic.results import load_records, make_record, result_exists, write_record  # noqa: E402
from transfer_common import score_decoders  # noqa: E402

EXPERIMENT = "ws2b_readins"
VARIANT = "per_session_readins"           # config["variant"] of arm (ii) records
SHARED_VARIANT = "standard"               # the WS2 records that are arm (i)
K_VALUES = ("4", "all")
PRIMARY_K = "all"
SEEDS = ws2.SEEDS
PRIMARY, SECONDARY, READOUTS = ws2.PRIMARY, ws2.SECONDARY, ws2.READOUTS

# Amendment item 7.
DECISION_ALPHA = 0.05
DECISION_MIN_SIGN = 6                     # of the 7 evaluation sessions


def run_id(k, subset, seed):
    """Same id as the paired WS2 standard run (they live in different experiment folders)."""
    return ws2.run_id(k, subset, seed)


# --------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------

def train_or_load(X_list, device, seed, cfg, use_dca, model_path, meta):
    """Train arm (ii), or reload it if a previous attempt of this run saved it."""
    import torch
    if model_path.exists():
        saved = torch.load(model_path, map_location=device, weights_only=False)
        if saved["meta"] != meta:
            raise ValueError(f"{model_path} was saved for a different configuration")
        model = make_cpic(saved["xdim"], device, cfg)
        model.load_state_dict(saved["state_dict"])
        encoders = torch.nn.ModuleList([copy.deepcopy(model.encoder) for _ in saved["encoder_states"]])
        for enc, state in zip(encoders, saved["encoder_states"]):
            enc.load_state_dict(state)
        print(f"reloaded per-session model {model_path}", flush=True)
        return model, encoders, saved["info"], {"train_s": 0.0, "reloaded": True}
    t0 = time.perf_counter()
    model, encoders, info = fit_pooled_per_session(X_list, device, seed, cfg, use_dca=use_dca)
    train_s = time.perf_counter() - t0
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = model_path.with_name(model_path.name + f".{os.getpid()}.tmp")
    torch.save({"state_dict": model.state_dict(), "encoder_states": [e.state_dict() for e in encoders],
                "xdim": int(X_list[0].shape[1]), "cfg": cfg, "info": info, "meta": meta}, tmp)
    os.replace(tmp, model_path)
    return model, encoders, info, {"train_s": train_s, "reloaded": False}


# --------------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------------

def select_source_readin(model, encoders, names, X_train, cfg, seed):
    """
    The source read-in whose latents of the target's UNLABELED train split score highest
    under the frozen shared critic (mean-latent InfoNCE). Neural-only. Returns (name, scores).
    """
    scratch = copy.deepcopy(model)
    scores = {}
    for name, enc in zip(names, encoders):
        scratch.encoder.load_state_dict(enc.state_dict())
        scores[name] = ws2.critic_bound(scratch, model.critic, X_train, cfg["batch_size"], seed)
    return max(scores, key=scores.get), scores


def evaluate_target(model, encoders, names, decoders, target, cfg, seed, device, eval_index,
                    refine=True, fewshot_minutes=ws2.FEWSHOT_MINUTES):
    """WS2's evaluation with ``model`` = mean read-in + shared critic, plus the selected read-in."""
    out, timings = ws2.evaluate_target(model, decoders, target, cfg, seed, device, eval_index,
                                       refine=refine, fewshot_minutes=fewshot_minutes)
    t0 = time.perf_counter()
    X = ws2.neural(target)
    Y = ws2.session_targets(target)
    best, scores = select_source_readin(model, encoders, names, X["train"], cfg, seed)
    chosen = with_encoder(model, encoders[names.index(best)].state_dict())
    out["selected_source_readin"] = {
        "source": best, "train_bound_by_source": scores,
        "frozen_pooled_decoder": score_decoders(decoders, encode(chosen, X["test"]),
                                                {r: Y[r]["test"] for r in READOUTS}),
        "bound_pooled_critic_test": ws2.critic_bound(chosen, model.critic, X["test"],
                                                     cfg["batch_size"], seed)}
    timings["selected_source_readin_s"] = time.perf_counter() - t0
    return out, timings


def source_readouts(model, encoders, names, X_src, Y_src, decoders, cfg, seed):
    """
    Per source session: test-split decoder R² and shared-critic bound with its OWN read-in and
    with the MEAN read-in (what the mean read-in gives up in distribution). Neural metrics
    plus the frozen decoders' in-distribution scores.
    """
    out = {}
    for name, enc in zip(names, encoders):
        own = with_encoder(model, enc.state_dict())
        entry = {}
        for label, m in (("own_readin", own), ("mean_readin", model)):
            entry[label] = {
                "frozen_pooled_decoder_test": score_decoders(
                    decoders, encode(m, X_src[name]["test"]), {r: Y_src[name][r]["test"] for r in READOUTS}),
                "bound_pooled_critic_test": ws2.critic_bound(m, model.critic, X_src[name]["test"],
                                                             cfg["batch_size"], seed)}
        out[name] = entry
    return out


def run_one(k, subset, seed, *, out_dir, model_dir=None, device="cpu", cfg=BENCHMARK, use_dca=True,
            refine=True, fewshot_minutes=ws2.FEWSHOT_MINUTES, split=None, prep=ws2.PREP):
    """
    Train arm (ii) for one (K, subset, seed) and evaluate it on every evaluation session; write
    one record. Returns the record path, or None if the record already exists.
    """
    from cpic.models import use_factorized_critic
    split = ws2.load_split() if split is None else split
    rid = run_id(k, subset, seed)
    if result_exists(out_dir, EXPERIMENT, rid):
        print(f"[skip] {rid}: record exists", flush=True)
        return None
    use_factorized_critic(True)  # as every WS2 arm
    model_dir = Path(model_dir) if model_dir is not None else ws2.default_model_dir()
    timings = {}

    t0 = time.perf_counter()
    sources, reference, excluded = ws2.load_sessions(ws2.source_names(split, k, subset), prep)
    targets, _, excluded_eval = ws2.load_sessions(split["evaluation"], prep, reference=reference)
    excluded.update(excluded_eval)
    timings["load_s"] = time.perf_counter() - t0
    if not sources:
        raise RuntimeError("no usable source sessions")
    names = list(sources)

    X_src = {n: ws2.neural(s) for n, s in sources.items()}
    meta = {"run_id": rid, "sources": names, "seed": int(seed), "variant": VARIANT,
            "use_dca": bool(use_dca), "cfg": dict(cfg)}
    model_path = model_dir / EXPERIMENT / f"{rid}.pt"
    model, encoders, info, train_timing = train_or_load(
        [X_src[n]["train"] for n in names], device, seed, cfg, use_dca, model_path, meta)
    timings.update(train_timing)
    print(f"{rid} (per-session read-ins): {len(names)} sources, {info['total_steps']} steps, "
          f"final train I_pred {info['final_train_I_predictive']:.3f}", flush=True)

    # Frozen decoders on pooled SOURCE train latents, each source through its OWN read-in.
    t0 = time.perf_counter()
    Z_train = [encode(with_encoder(model, enc.state_dict()), X_src[n]["train"])
               for n, enc in zip(names, encoders)]
    Y_src = {n: ws2.session_targets(sources[n]) for n in names}
    decoders = ws2.fit_pooled_decoders(Z_train, [{r: Y_src[n][r]["train"] for r in READOUTS} for n in names])
    source_metrics = source_readouts(model, encoders, names, X_src, Y_src, decoders, cfg, seed)
    timings["source_readouts_s"] = time.perf_counter() - t0

    target_metrics = {}
    for i, name in enumerate(split["evaluation"]):
        if name not in targets:
            continue
        target_metrics[name], t = evaluate_target(model, encoders, names, decoders, targets[name], cfg,
                                                  seed, device, i, refine=refine,
                                                  fewshot_minutes=fewshot_minutes)
        timings.update({f"{name}/{key}": v for key, v in t.items()})
        zs = target_metrics[name]["zero_shot"]["frozen_pooled_decoder"][PRIMARY]["r2_mean"]
        print(f"  {name}: zero-shot (mean read-in) velocity R² {zs:+.3f}", flush=True)

    config = {"k": ws2.k_label(k), "k_numeric": ws2.k_numeric(k, split), "subset": int(subset),
              "seed": int(seed), "variant": VARIANT, "paired_ws2_run_id": rid,
              "model_cfg": dict(cfg), "use_dca_init": bool(use_dca),
              "dca_init": "shared: one DCA on the list of source train arrays, copied into every read-in",
              "per_session_readins": True, "heldout_readin": "mean_of_source_readins",
              "factorized_critic": True, "single_session_batches": True,
              "refine_arms": list(ws2.REFINE_ARMS) if refine else [],
              "fewshot_minutes": [str(m) for m in fewshot_minutes], "pca_dim": ws2.PCA_DIM,
              "prep": prep.key_dict(), "split_seed": split.get("seed"), "model_path": str(model_path)}
    metrics = {"training": {k_: v for k_, v in info.items() if k_ != "history"},
               "sources": source_metrics, "targets": target_metrics, "primary_readout": PRIMARY,
               "excluded_sessions": excluded}
    record = make_record(EXPERIMENT, rid, config, metrics,
                         sessions={"source": names, "target": list(target_metrics)},
                         splits={n: s["splits"] for n, s in {**sources, **targets}.items()},
                         timings=timings, extra={"train_history": info["history"]})
    path = write_record(record, out_dir)
    print(f"{rid} -> {path}", flush=True)
    return path


# --------------------------------------------------------------------------------------------
# Statistics (exact, by enumeration; n = 7 sessions)
# --------------------------------------------------------------------------------------------

def wilcoxon_exact(d):
    """
    Exact two-sided Wilcoxon signed-rank test by enumerating all 2^n sign flips.
    Zeros are dropped (Wilcoxon's convention); tied |d| get average ranks.
    Returns {"n", "w_plus", "w_minus", "p"}; p is nan with no nonzero difference.
    """
    from scipy.stats import rankdata
    d = np.asarray([x for x in d if x != 0], dtype=float)
    n = len(d)
    if n == 0:
        return {"n": 0, "w_plus": 0.0, "w_minus": 0.0, "p": float("nan")}
    ranks = rankdata(np.abs(d))
    w_plus = float(ranks[d > 0].sum())
    center = ranks.sum() / 2.0
    signs = np.array(list(product((0.0, 1.0), repeat=n)))           # (2^n, n)
    null = signs @ ranks
    p = float(np.mean(np.abs(null - center) >= abs(w_plus - center) - 1e-9))
    return {"n": n, "w_plus": w_plus, "w_minus": float(ranks.sum() - w_plus), "p": p}


def sign_test_exact(n_pos, n_neg):
    """Exact two-sided binomial sign test (p = 1/2), ties already excluded."""
    n = n_pos + n_neg
    if n == 0:
        return float("nan")
    k = min(n_pos, n_neg)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return float(min(1.0, 2 * tail))


LABELS = ("per_session_better", "shared_better", "no_detectable_difference")


def paired(table_ii, table_i, sessions, labels=LABELS):
    """
    Per-session (ii) − (i), sign counts, exact Wilcoxon and sign test, and the amendment's
    label: labels[0] if the difference is > 0 in >= 6 sessions and Wilcoxon p < 0.05,
    labels[1] if < 0 in >= 6 sessions and p < 0.05, else labels[2].
    """
    common = [s for s in sessions if s in table_ii and s in table_i]
    d = {s: table_ii[s] - table_i[s] for s in common}
    n_pos = int(sum(v > 0 for v in d.values()))
    n_neg = int(sum(v < 0 for v in d.values()))
    w = wilcoxon_exact(list(d.values()))
    if n_pos >= DECISION_MIN_SIGN and w["p"] < DECISION_ALPHA:
        label = labels[0]
    elif n_neg >= DECISION_MIN_SIGN and w["p"] < DECISION_ALPHA:
        label = labels[1]
    else:
        label = labels[2]
    return {"delta": d, "n_sessions": len(d), "n_positive": n_pos, "n_negative": n_neg,
            "mean_delta": float(np.mean(list(d.values()))) if d else float("nan"),
            "wilcoxon": w, "sign_test_p": sign_test_exact(n_pos, n_neg), "label": label,
            "arm_ii": {s: table_ii[s] for s in common}, "arm_i": {s: table_i[s] for s in common}}


# --------------------------------------------------------------------------------------------
# Summary: the amendment's decision rule
# --------------------------------------------------------------------------------------------

def r2(arm, readout=PRIMARY):
    return lambda t: t[arm]["frozen_pooled_decoder"][readout]["r2_mean"]


def bound(arm):
    return lambda t: t[arm]["bound_pooled_critic_test"]


def run_key(r):
    c = r["config"]
    return (c["k"], int(c["subset"]), int(c["seed"]))


def paired_records(ws2_records, ws2b_records):
    """Arm (i) and arm (ii) records restricted to the (K, subset, seed) runs both arms have."""
    ii = [r for r in ws2b_records if r["config"].get("variant") == VARIANT]
    i = [r for r in ws2_records if r["config"].get("variant") == SHARED_VARIANT]
    both = {run_key(r) for r in ii} & {run_key(r) for r in i}
    return [r for r in i if run_key(r) in both], [r for r in ii if run_key(r) in both]


def complete(records_i, getter_i, records_ii, getter_ii, k, split):
    """Every (subset, seed) of K, in both arms, has the quantity for all 7 evaluation sessions."""
    grid = {(k, sub, seed) for sub in range(len(split["subsets"][k])) for seed in SEEDS}

    def ok(records, getter):
        have = {}
        for r in records:
            if run_key(r) not in grid:
                continue
            n = 0
            for s in split["evaluation"]:
                try:
                    v = getter(r["metrics"]["targets"][s])
                except (KeyError, TypeError):
                    continue
                n += v is not None and bool(np.isfinite(v))
            have[run_key(r)] = n == len(split["evaluation"])
        return set(have) == grid and all(have.values())
    return ok(records_i, getter_i) and ok(records_ii, getter_ii)


def compare(records_i, records_ii, k, split, getter_ii, getter_i=None):
    getter_i = getter_ii if getter_i is None else getter_i
    t_ii = ws2.cell_means(records_ii, getter_ii, VARIANT).get(k, {})
    t_i = ws2.cell_means(records_i, getter_i, SHARED_VARIANT).get(k, {})
    out = paired(t_ii, t_i, split["evaluation"])
    out["complete"] = complete(records_i, getter_i, records_ii, getter_ii, k, split)
    return out


def within_ii(records_ii, k, split, getter_a, getter_b):
    """Within arm (ii): a − b per session (cell means of the per-run difference), sign counts."""
    t = ws2.cell_means(records_ii, lambda x: getter_a(x) - getter_b(x), VARIANT).get(k, {})
    zero = {s: 0.0 for s in t}
    out = paired(t, zero, split["evaluation"], labels=("first_better", "second_better",
                                                       "no_detectable_difference"))
    out.pop("arm_i")
    return out


def fewshot_ii(records_ii, readout=PRIMARY):
    """{K: {minutes: {representation: mean over sessions}}} for arm (ii) (mean read-in)."""
    out = {}
    for rep in ws2.FEWSHOT_REPRESENTATIONS:
        for minutes in ws2.FEWSHOT_MINUTES:
            key = "full" if minutes == "full" else f"{float(minutes):g}min"

            def get(t, key=key, rep=rep):
                entry = t["few_shot"][key]
                return entry[rep][readout]["r2_mean"] if entry.get("available") else None
            for k, by_s in ws2.cell_means(records_ii, get, VARIANT).items():
                out.setdefault(k, {}).setdefault(key, {})[rep] = float(np.mean(list(by_s.values())))
    return out


def diagnostics(records_i, records_ii, k):
    """Run-averaged read-in distances and source in-distribution readouts (descriptive)."""
    ii = [r for r in records_ii if r["config"]["k"] == k]
    i = [r for r in records_i if r["config"]["k"] == k]
    if not ii:
        return {}

    def mean(values):
        values = [v for v in values if v is not None and np.isfinite(v)]
        return float(np.mean(values)) if values else None

    def src(records, path):
        vals = []
        for r in records:
            for m in r["metrics"]["sources"].values():
                x = m
                for p in path:
                    x = x[p]
                vals.append(x)
        return mean(vals)
    fd = ("frozen_pooled_decoder_test", PRIMARY, "r2_mean")
    by_key = {run_key(r): r for r in i}
    return {
        "readin_relative_change_from_init": mean(
            [np.mean(r["metrics"]["training"]["readin_relative_change_from_init"]) for r in ii]),
        "readin_relative_distance_to_mean": mean(
            [np.mean(r["metrics"]["training"]["readin_relative_distance_to_mean"]) for r in ii]),
        "final_train_I_predictive": {"per_session": mean([r["metrics"]["training"]["final_train_I_predictive"] for r in ii]),
                                     "shared": mean([r["metrics"]["training"]["final_train_I_predictive"] for r in i])},
        "source_test_velocity_r2": {"per_session_own_readin": src(ii, ("own_readin",) + fd),
                                    "per_session_mean_readin": src(ii, ("mean_readin",) + fd),
                                    "shared": src(i, fd)},
        "source_test_bound": {"per_session_own_readin": src(ii, ("own_readin", "bound_pooled_critic_test")),
                              "per_session_mean_readin": src(ii, ("mean_readin", "bound_pooled_critic_test")),
                              "shared": src(i, ("bound_pooled_critic_test",))},
        "n_runs": {"per_session": len(ii), "shared": len(i)},
        # Same recipe check: each paired run took the same number of optimizer steps.
        "steps_match_paired_ws2_run": all(
            r["metrics"]["training"]["total_steps"] == by_key[run_key(r)]["metrics"]["training"]["total_steps"]
            for r in ii if run_key(r) in by_key),
    }


def summarize_records(ws2_records, ws2b_records, split):
    records_i, records_ii = paired_records(ws2_records, ws2b_records)
    primary = compare(records_i, records_ii, PRIMARY_K, split, r2("refine_pretrained"))
    verdict = primary["label"] if primary["complete"] else None
    summary = {"primary": {**primary, "k": PRIMARY_K, "verdict": verdict,
                           "rule": f"(ii) − (i) refined velocity R² at K={PRIMARY_K}: same sign in "
                                   f">= {DECISION_MIN_SIGN}/7 sessions and exact two-sided Wilcoxon "
                                   f"p < {DECISION_ALPHA}"},
               "secondary": {}, "within_per_session": {}, "few_shot_velocity_per_session": fewshot_ii(records_ii),
               "diagnostics": {}}
    for k in [k for k in K_VALUES if k in split["subsets"]]:
        sec = {
            "refined_velocity": compare(records_i, records_ii, k, split, r2("refine_pretrained")),
            "zero_shot_velocity": compare(records_i, records_ii, k, split, r2("zero_shot")),
            "refined_position": compare(records_i, records_ii, k, split, r2("refine_pretrained", SECONDARY)),
            "zero_shot_position": compare(records_i, records_ii, k, split, r2("zero_shot", SECONDARY)),
            "bound_zero_shot_own_critic": compare(records_i, records_ii, k, split, bound("zero_shot")),
            "bound_refined_own_critic": compare(records_i, records_ii, k, split, bound("refine_pretrained")),
            "selected_source_readin_vs_shared_zero_shot": compare(
                records_i, records_ii, k, split, r2("selected_source_readin"), r2("zero_shot")),
        }
        if k == PRIMARY_K:
            sec.pop("refined_velocity")  # that is the primary
        summary["secondary"][k] = sec
        pre = r2("refine_pretrained")
        summary["within_per_session"][k] = {
            f"refine_pretrained_minus_{arm}": within_ii(records_ii, k, split, pre, r2(arm))
            for arm in ("zero_shot", "refine_random", "refine_fresh", "refine_pretrained_shuffled")}
        summary["within_per_session"][k]["selected_minus_mean_zero_shot"] = within_ii(
            records_ii, k, split, r2("selected_source_readin"), r2("zero_shot"))
        summary["diagnostics"][k] = diagnostics(records_i, records_ii, k)
    return summary


def fmt(x):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def print_paired(title, c):
    print(f"\n### {title}")
    if not c["delta"]:
        print("(no paired data)")
        return
    print("| session | (ii) per-session | (i) shared | Δ |\n|---|---|---|---|")
    for s, d in c["delta"].items():
        ii = c.get("arm_ii", {}).get(s)
        i = c.get("arm_i", {}).get(s)
        print(f"| {s} | {fmt(ii)} | {fmt(i)} | {fmt(d)} |")
    w = c["wilcoxon"]
    print(f"Δ > 0 in {c['n_positive']}/{c['n_sessions']} (< 0 in {c['n_negative']}), mean Δ {fmt(c['mean_delta'])}; "
          f"exact Wilcoxon p {w['p']:.4f} (W+ {w['w_plus']:g}, W− {w['w_minus']:g}); sign test p "
          f"{c['sign_test_p']:.4f}; label: {c['label']}"
          + ("" if c.get("complete", True) else " (INCOMPLETE)"))


def summarize(results_dir, split=None):
    split = ws2.load_split() if split is None else split
    ws2b_records = load_records(results_dir, EXPERIMENT)
    ws2_records = load_records(results_dir, ws2.EXPERIMENT)
    if not ws2b_records:
        print(f"No {EXPERIMENT} records in {results_dir}")
        return None
    summary = summarize_records(ws2_records, ws2b_records, split)
    counts = {}
    for r in ws2b_records:
        counts[r["config"]["k"]] = counts.get(r["config"]["k"], 0) + 1
    print("## WS2b records (arm ii): " + ", ".join(f"K={k}: {n}" for k, n in sorted(counts.items())))
    p = summary["primary"]
    print_paired(f"PRIMARY: refined frozen-decoder velocity R², K={PRIMARY_K}, (ii) − (i)", p)
    verdict = {None: "INCOMPLETE (not every session has all 3 seeds in both arms)",
               "per_session_better": "PER-SESSION READ-INS BETTER",
               "shared_better": "SHARED READ-IN BETTER",
               "no_detectable_difference": "NO DETECTABLE DIFFERENCE"}[p["verdict"]]
    print(f"**Decision: {verdict}**  ({p['rule']})")
    for k in summary["secondary"]:
        print(f"\n## Secondary, K={k}")
        for name, c in summary["secondary"][k].items():
            print_paired(f"{name} (K={k})", c)
        print(f"\n## Within arm (ii), K={k} (Gate 3 form)")
        for name, c in summary["within_per_session"][k].items():
            print(f"{name}: > 0 in {c['n_positive']}/{c['n_sessions']}, mean {fmt(c['mean_delta'])}, "
                  f"Wilcoxon p {c['wilcoxon']['p']:.4f}")
        print(f"\n## Diagnostics, K={k}\n" + json.dumps(summary["diagnostics"][k], indent=1, default=float))
    print("\n### Few-shot velocity R², arm (ii) mean read-in (mean over evaluation sessions)")
    for k, by_min in summary["few_shot_velocity_per_session"].items():
        print(f"K={k}: " + "; ".join(f"{m}: " + ", ".join(f"{rep} {fmt(v)}" for rep, v in reps.items())
                                     for m, reps in by_min.items()))
    out = Path(results_dir) / "ws2b_readins_summary.json"  # not inside ws2b_readins/, where records live
    out.write_text(json.dumps(summary, indent=1, default=float))
    print(f"\nwrote {out}")
    return summary


# --------------------------------------------------------------------------------------------
# NERSC commands
# --------------------------------------------------------------------------------------------

UV = "uv run --extra dca python experiments/nov23/ws2b_readins.py run"
COMMANDS_STEM = "ws2b_readins"


def nersc_commands(split, out="results/nov23"):
    """K = all first (the longest runs and the primary), then K = 4."""
    lines = []
    for k in ("all", "4"):
        for subset in range(len(split["subsets"][k])):
            for seed in SEEDS:
                lines.append(f"{UV} --k {k} --subset {subset} --seed {seed} --device cuda --out {out}")
    return lines


def write_commands(directory, split=None):
    split = ws2.load_split() if split is None else split
    path = Path(directory) / f"{COMMANDS_STEM}_commands.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = nersc_commands(split)
    path.write_text("# WS2b per-session read-ins (arm ii): one model per line, evaluated on all 7 "
                    "evaluation sessions.\n# Arm (i) is the existing WS2 records; nothing of WS2 is rerun.\n"
                    f"# Generated by: python experiments/nov23/ws2b_readins.py make-commands {directory}\n"
                    + "\n".join(lines) + "\n")
    print(f"wrote {len(lines)} commands to {path}")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="train one per-session-read-in model and evaluate it")
    r.add_argument("--k", required=True, help="4 or all (any WS2 K works; only 4 and all are registered)")
    r.add_argument("--subset", type=int, default=0)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", default=str(ws2.REPO_ROOT / "results" / "nov23"))
    r.add_argument("--model-dir", default=None, help="default $SCRATCH/cpic-ws2-models")
    r.add_argument("--device", default="auto")
    r.add_argument("--no-dca-init", action="store_true", help="debug only: skip DCA initialization")
    r.add_argument("--no-refine", action="store_true", help="debug only: skip the refinement arms")
    s = sub.add_parser("summarize", help="the WS2b decision rule and secondary comparisons")
    s.add_argument("results_dir")
    m = sub.add_parser("make-commands", help="write the NERSC command file")
    m.add_argument("directory")
    args = parser.parse_args(argv)

    if args.command == "summarize":
        summarize(args.results_dir)
    elif args.command == "make-commands":
        write_commands(args.directory)
    else:
        from cpic.utils.helpers import resolve_device
        run_one(ws2.k_label(args.k), args.subset, args.seed, out_dir=args.out, model_dir=args.model_dir,
                device=resolve_device(args.device), use_dca=not args.no_dca_init,
                refine=not args.no_refine)


if __name__ == "__main__":
    main()
