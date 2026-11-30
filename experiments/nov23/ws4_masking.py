"""
WS4: does zero-fill dropout training make CPIC robust to WITHIN-session missing neurons?
(Pre-registration: experiments/nov23/PREREG.md, WS4 amendment. Rationale:
experiments/nov23/ws4/DESIGN.md.)

Setting: one session at a time, sorted M1 units with the train-split 0.5 Hz filter
(PrepConfig(representation="unit", fixed_coordinates=False)). Every column is centered with its own
train mean, so a zero-filled ("missing") unit sits exactly at its training mean. No availability
indicators anywhere: the encoder never learns which units are missing.

Training arms (CPIC benchmark recipe, DCA init on the clean train split, 10 epochs):
    none      no dropout
    iid       per minibatch, p ~ U(0, 0.5); each unit is zeroed independently with prob. p
    grouped   per minibatch, p ~ U(0, 0.5); each ELECTRODE is zeroed with prob. p, taking every
              unit sorted on it (all units on one electrode drop together)
    iid_p25   CPIC.fit(neuron_dropout_p=0.25) exactly as-is: the monograph's setting (secondary)
    subset    redundancy ceiling: no-dropout CPIC retrained from scratch on only the units kept
              by the first iid evaluation mask at 10/25/50% missing

The iid and grouped arms use CPIC's own mechanism (one mask per minibatch, shared by every window,
every time step, past and future; masked units multiplied by 0), applied by a forward pre-hook on
the CPIC module during fit (``MinibatchDropout``), because CPIC.fit only offers a fixed p and
CPIC.py stays unchanged. With p fixed and iid groups the hook reproduces
``neuron_dropout_p`` bit for bit (tests/test_ws4_masking.py).

Evaluation (behavior enters ONLY here, after training):
    masks      iid (units) and grouped (whole electrodes, until >= the target number of units is
               dropped) at 10/25/50% missing, 5 masks each, plus iid at 75/90% for the redundancy
               curve. Masks depend only on (session columns, kind, level, rep, EVAL_MASK_SEED), so
               every arm and seed sees the same masks. A mask zero-fills the same units in the
               train, val and test splits (a recording that lacks those units throughout).
    frozen     linear decoders fit on the model's CLEAN train latents, applied unchanged to
               masked test latents (PRIMARY: cursor velocity; window 3, offsets 5/10/15)
    frozen_lag0  the same frozen decoder at offset 0 (secondary: concurrent decoding has a much
               higher ceiling on short center-out reaches than 250-750 ms ahead)
    refit      decoders refit on masked train latents, scored on masked test latents
    bound      held-out InfoNCE predictive bound of masked test data under the model's own critic
    latent     clean-vs-masked test latent displacement (mean shift, rms) and variance ratio

One record per (session, arm, seed): <out>/ws4_masking/<session>__<arm>__seed<k>.json.

    PYTHONPATH=src python experiments/nov23/ws4_masking.py select --out results/nov23
    PYTHONPATH=src python experiments/nov23/ws4_masking.py run --session sub-C_ses-CO-20131003 --arm iid --seed 0
    PYTHONPATH=src python experiments/nov23/ws4_masking.py commands --forecast --out results/nov23 --path scripts/nersc/ws4_masking_commands.txt
    PYTHONPATH=src python experiments/nov23/ws4_masking.py summarize --out results/nov23
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experiments" / "cross_session"))  # transfer_common

from cpic.evaluation import cursor_velocity, encode, fit_linear_decoder, heldout_bounds  # noqa: E402
from cpic.exp_utils.registry import PrepConfig, get_session, parse_session_name, session_roles  # noqa: E402
from cpic.multisession import BENCHMARK, make_cpic, seed_everything  # noqa: E402
from cpic.results import load_records, make_record, result_exists, write_record  # noqa: E402
from cpic.utils.data import PastFutureDataset  # noqa: E402
from transfer_common import fit_source_decoders, refit_probes, score_decoders  # noqa: E402

EXPERIMENT = "ws4_masking"
SESSIONS_PATH = REPO_ROOT / "experiments" / "nov23" / "ws4_sessions.json"

PREP = PrepConfig(representation="unit", region="M1", fixed_coordinates=False)  # sorted units, 0.5 Hz on train
CFG = BENCHMARK
SEEDS = (0, 1, 2)
ARMS = ("none", "iid", "grouped", "iid_p25", "subset")
TRAIN_DROPOUT = {"iid": ("iid", 0.0, 0.5), "grouped": ("grouped", 0.0, 0.5)}  # (groups, p_low, p_high)
P_FIXED = 0.25                     # iid_p25 arm: CPIC.fit's neuron_dropout_p, as-is
MASK_KINDS = ("iid", "grouped")
LEVELS = (0.10, 0.25, 0.50)        # pre-registered evaluation grid (plus 0%)
CURVE_LEVELS = (0.75, 0.90)        # iid only: extends the redundancy curve (evaluation-only)
SUBSET_LEVELS = LEVELS             # retrained ceiling needs >= ydim kept units (true at 50% by MIN_UNITS)
N_MASKS = 5
EVAL_MASK_SEED = 20261118
MIN_UNITS = 2 * CFG["ydim"]        # inclusion: >= 64 kept units, so 50% masking leaves >= ydim units
MAX_CLOCK_GAP_S = 1.0              # inclusion: no recording-clock jump longer than this
MAX_SILENT_RUN_S = 5.0             # inclusion: no stretch this long without any spike (where reported)
TARGETS = ("velocity", "position_restandardized")
PRIMARY = {"readout": "frozen", "target": "velocity", "kind": "iid", "level": 0.25,
           "arm": "iid", "baseline": "none"}
DATASETS = ("perich", "indy", "loco")     # perich = the pre-registered primary dataset

# Decision rule (same form as PREREG section 1 / WS1): Delta > 0 in >= 75% of sessions AND a
# two-sided Wilcoxon p < 0.05; Wilcoxon only with >= 10 sessions (section 0.6).
DECISION_FRACTION = 0.75
DECISION_ALPHA = 0.05
MIN_SESSIONS_WILCOXON = 10


# --------------------------------------------------------------------------------------------
# Masks
# --------------------------------------------------------------------------------------------

KIND_CODE = {"iid": 1, "grouped": 2}


def eval_mask(groups, kind, level, rep, seed=EVAL_MASK_SEED):
    """
    Boolean keep-vector over unit columns for one evaluation mask.

    iid      drop exactly round(level * n) units, uniformly without replacement.
    grouped  shuffle the electrodes, then drop whole electrodes in that order until at least
             round(level * n) units are dropped (overshoot <= units on one electrode - 1).
    Depends only on (groups, kind, level, rep, seed): every arm and seed gets the same masks.
    """
    groups = np.asarray(groups)
    n = len(groups)
    keep = np.ones(n, dtype=bool)
    target = int(round(level * n))
    if target == 0:
        return keep
    rng = np.random.default_rng(np.random.SeedSequence([seed, KIND_CODE[kind], int(round(level * 10000)), rep]))
    if kind == "iid":
        keep[rng.choice(n, size=target, replace=False)] = False
    elif kind == "grouped":
        dropped = 0
        for electrode in rng.permutation(np.unique(groups)):
            if dropped >= target:
                break
            on = groups == electrode
            keep[on] = False
            dropped += int(on.sum())
    else:
        raise ValueError(f"unknown mask kind {kind!r}")
    return keep


def evaluation_masks(groups):
    """[(kind, level, rep, keep)] for the clean condition, the pre-registered grid and the curve."""
    masks = [("clean", 0.0, 0, np.ones(len(groups), dtype=bool))]
    for kind in MASK_KINDS:
        for level in LEVELS:
            masks += [(kind, level, r, eval_mask(groups, kind, level, r)) for r in range(N_MASKS)]
    for level in CURVE_LEVELS:
        masks += [("iid", level, r, eval_mask(groups, "iid", level, r)) for r in range(N_MASKS)]
    return masks


# --------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------

class MinibatchDropout:
    """
    Zero-fill dropout inside ``CPIC.fit``, by a forward pre-hook on the CPIC module.

    Per call of ``model(X_past, X_future)`` (= per minibatch in ``CPIC.fit``): draw p (fixed, or
    U(p_low, p_high) from its own numpy generator), then one uniform per GROUP from a torch
    generator on the model device, keep a group iff uniform >= p, and multiply both windows by
    the resulting per-column mask. This is CPIC's own ``neuron_dropout_p`` mechanism (same shape,
    same generator placement, same comparison); with iid groups and p_low == p_high it draws
    the identical masks. Its RNGs are separate from torch's global RNG, so batch order and latent
    noise match the no-dropout arm exactly.
    """

    def __init__(self, model, groups, p_low, p_high, seed):
        if not 0.0 <= p_low <= p_high < 1.0:
            raise ValueError(f"need 0 <= p_low <= p_high < 1; got {p_low}, {p_high}")
        self.model = model
        _, self.group_of_column = np.unique(np.asarray(groups), return_inverse=True)
        self.n_groups = int(self.group_of_column.max()) + 1
        self.index = torch.as_tensor(self.group_of_column, dtype=torch.long, device=model.device)
        self.p_low, self.p_high = float(p_low), float(p_high)
        generator_device = "cuda" if str(model.device).startswith("cuda") else "cpu"
        self.generator = torch.Generator(device=generator_device)
        self.generator.manual_seed(int(seed))
        self.p_rng = np.random.default_rng([int(seed), 4])
        self.kept_fraction, self.p_drawn = [], []
        self.handle = None

    def _hook(self, module, args):
        X_past, X_future = args[0], args[1]
        p = self.p_low if self.p_low == self.p_high else float(self.p_rng.uniform(self.p_low, self.p_high))
        draw = torch.rand(1, 1, self.n_groups, device=self.model.device, generator=self.generator) >= p
        mask = draw[..., self.index].to(X_past.dtype)
        self.p_drawn.append(p)
        self.kept_fraction.append(float(mask.mean()))
        return (X_past * mask, X_future * mask) + tuple(args[2:])

    def __enter__(self):
        self.handle = self.model.register_forward_pre_hook(self._hook)
        return self

    def __exit__(self, *exc):
        self.handle.remove()
        self.handle = None

    def summary(self):
        k = np.asarray(self.kept_fraction)
        return {"n_batches": int(len(k)), "p_mean": float(np.mean(self.p_drawn)) if len(k) else None,
                "kept_fraction_mean": float(k.mean()) if len(k) else None,
                "kept_fraction_min": float(k.min()) if len(k) else None,
                "kept_fraction_max": float(k.max()) if len(k) else None}


def fit_cpic(X_train, device, seed, cfg=CFG, use_dca=True, dropout=None, groups=None,
             neuron_dropout_p=0.0, verbose=False):
    """
    ``cpic.multisession.fit_standard`` (seed, DCA init on CLEAN train data, CPIC.fit for a fixed
    number of epochs), optionally inside a ``MinibatchDropout`` context. Returns (model, info).
    """
    from cpic.utils.helpers import DCA_init
    seed_everything(seed)
    init_weights = (DCA_init(X_train, T=cfg["T"], d=cfg["ydim"], n_init=cfg["n_init_dca"])
                    if use_dca else None)
    model = make_cpic(X_train.shape[1], device, cfg)
    fit_kwargs = dict(init_weights=init_weights, epochs=cfg["epochs"], batch_size=cfg["batch_size"],
                      lr=cfg["lr"], early_stop=cfg["epochs"] + 1, verbose=verbose,
                      neuron_dropout_p=neuron_dropout_p, neuron_dropout_seed=seed)
    data = PastFutureDataset([X_train], window_size=cfg["T"])
    info = {}
    if dropout is None:
        model.fit(data, **fit_kwargs)
    else:
        kind, p_low, p_high = dropout
        cols = np.arange(X_train.shape[1]) if kind == "iid" else np.asarray(groups)
        with MinibatchDropout(model, cols, p_low, p_high, seed) as hook:
            model.fit(data, **fit_kwargs)
        info["dropout"] = {"groups": kind, "p_low": p_low, "p_high": p_high, **hook.summary()}
    # > 0 only when the window count is 1 mod batch_size (see CPIC.fit; PREREG WS4 fix, Nov 23).
    info["n_skipped_single_window_batches"] = int(getattr(model, "n_skipped_single_window_batches", 0))
    info["final_I_predictive"] = float(model.final_mean_I_predictive)
    info["final_I_compress"] = float(model.final_mean_I_compress)
    return model, info


# --------------------------------------------------------------------------------------------
# Readouts
# --------------------------------------------------------------------------------------------

def behavior_targets(session):
    """Velocity (finite difference of cursor position) and train-standardized position, per split."""
    bin_width_s = session["cfg"]["bin_width_s"]
    pos = {s: np.asarray(session["Y"][s]["cursor_pos"], dtype=np.float64) for s in ("train", "test")}
    mu, sd = pos["train"].mean(axis=0), pos["train"].std(axis=0)
    return {"velocity": {s: cursor_velocity(p, bin_width_s) for s, p in pos.items()},
            "position_restandardized": {s: (p - mu) / sd for s, p in pos.items()}}


def latent_change(Z_clean, Z_masked):
    d = Z_masked - Z_clean
    var_c = Z_clean.var(axis=0).sum()
    return {"mean_shift_norm": float(np.linalg.norm(d.mean(axis=0))),
            "rms_displacement": float(np.sqrt((d ** 2).sum(axis=1).mean())),
            "clean_rms_spread": float(np.sqrt(var_c)),
            "variance_ratio": float(Z_masked.var(axis=0).sum() / var_c) if var_c > 0 else float("nan")}


def fit_lag0_decoders(Z_train, targets):
    """Frozen decoders at offset 0 only (window 3), same form as transfer_common's."""
    return {name: {0: fit_linear_decoder(Z_train, t["train"], 3, 0)} for name, t in targets.items()}


def evaluate(model, X, targets, keep, decoders, Z_clean_test, seed, decoders_lag0=None):
    """Every readout for one model under one mask (keep: boolean over columns)."""
    m = keep.astype(np.float32)
    Xm = {s: (X[s] * m).astype(np.float32) for s in ("train", "test")}
    Z = {s: encode(model, Xm[s]) for s in ("train", "test")}
    test_targets = {k: v["test"] for k, v in targets.items()}
    return {
        "frozen": score_decoders(decoders, Z["test"], test_targets),
        "frozen_lag0": score_decoders(decoders_lag0, Z["test"], test_targets) if decoders_lag0 else None,
        "refit": refit_probes(Z, targets),
        "bound": float(heldout_bounds(model, Xm["test"], CFG["batch_size"], seed=seed)["I_predictive_mean"]),
        "latent": latent_change(Z_clean_test, Z["test"]),
    }


def evaluate_model(model, X, targets, groups, seed):
    Z_clean = {s: encode(model, X[s]) for s in ("train", "test")}
    decoders = fit_source_decoders(Z_clean["train"], {k: v["train"] for k, v in targets.items()})
    decoders_lag0 = fit_lag0_decoders(Z_clean["train"], targets)
    out = []
    for kind, level, rep, keep in evaluation_masks(groups):
        out.append({"kind": kind, "level": float(level), "rep": int(rep),
                    "n_dropped": int((~keep).sum()), "frac_dropped": float((~keep).mean()),
                    **evaluate(model, X, targets, keep, decoders, Z_clean["test"], seed, decoders_lag0)})
    return out


def evaluate_subset(X, targets, groups, device, seed, use_dca):
    """Redundancy ceiling: CPIC retrained on the kept units only (no dropout, no masking)."""
    out = []
    for level in SUBSET_LEVELS:
        keep = eval_mask(groups, "iid", level, 0)
        Xk = {s: np.ascontiguousarray(X[s][:, keep]) for s in ("train", "test")}
        t0 = time.perf_counter()
        model, info = fit_cpic(Xk["train"], device, seed, use_dca=use_dca)
        ev = evaluate_model_clean(model, Xk, targets, seed)
        out.append({"kind": "subset", "level": float(level), "rep": 0, "n_kept": int(keep.sum()),
                    "frac_dropped": float((~keep).mean()), "train_s": time.perf_counter() - t0,
                    **info, **ev})
    return out


def evaluate_model_clean(model, X, targets, seed):
    Z = {s: encode(model, X[s]) for s in ("train", "test")}
    decoders = fit_source_decoders(Z["train"], {k: v["train"] for k, v in targets.items()})
    test_targets = {k: v["test"] for k, v in targets.items()}
    return {"frozen": score_decoders(decoders, Z["test"], test_targets),
            "frozen_lag0": score_decoders(fit_lag0_decoders(Z["train"], targets), Z["test"], test_targets),
            "refit": refit_probes(Z, targets),
            "bound": float(heldout_bounds(model, X["test"], CFG["batch_size"], seed=seed)["I_predictive_mean"])}


# --------------------------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------------------------

def run_id(name, arm, seed):
    return f"{name}__{arm}__seed{seed}"


def dataset_of(name):
    info = parse_session_name(name)
    return info.subject if info.dataset == "sabes" else "perich"


def run(name, arm, seed, device, out_dir, use_dca=True, session=None, ignore_inclusion=False):
    rid = run_id(name, arm, seed)
    if result_exists(out_dir, EXPERIMENT, rid):
        print(f"[skip] {rid}: record exists", flush=True)
        return None
    session = session or get_session(name, PREP)
    rule = inclusion(session)
    if not rule["included"] and not ignore_inclusion:
        print(f"[excluded] {rid}: {'; '.join(rule['reasons'])} (pre-registered rule; no record written)", flush=True)
        return None
    X = {s: np.asarray(session["X"][s], dtype=np.float32) for s in ("train", "test")}
    groups = np.asarray(session["columns"]["channel"])
    targets = behavior_targets(session)
    n_units = X["train"].shape[1]
    if n_units < CFG["ydim"]:
        raise ValueError(f"{name}: {n_units} units < ydim {CFG['ydim']} (DCA init needs d <= n)")
    timings, extra = {}, {}
    t0 = time.perf_counter()
    if arm == "subset":
        metrics = {"subset": evaluate_subset(X, targets, groups, device, seed, use_dca)}
        timings["total_s"] = time.perf_counter() - t0
    else:
        if arm == "iid_p25":
            model, info = fit_cpic(X["train"], device, seed, use_dca=use_dca, neuron_dropout_p=P_FIXED)
            info["dropout"] = {"groups": "iid", "p_low": P_FIXED, "p_high": P_FIXED,
                               "mechanism": "CPIC.fit neuron_dropout_p"}
        else:
            model, info = fit_cpic(X["train"], device, seed, use_dca=use_dca,
                                   dropout=TRAIN_DROPOUT.get(arm), groups=groups)
        timings["train_s"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        metrics = {"evaluations": evaluate_model(model, X, targets, groups, seed), "train": info}
        timings["evaluate_s"] = time.perf_counter() - t1
    _, units_per_electrode = np.unique(groups, return_counts=True)
    metrics["population"] = {"n_units": int(n_units), "n_electrodes": int(len(units_per_electrode)),
                             "units_per_electrode_max": int(units_per_electrode.max()),
                             "units_per_electrode_mean": float(units_per_electrode.mean())}
    metrics["primary"] = PRIMARY
    config = {"arm": arm, "seed": int(seed), "device": str(device), "model_cfg": CFG,
              "prep": PREP.key_dict(), "use_dca_init": bool(use_dca),
              "train_dropout": TRAIN_DROPOUT.get(arm) or ({"p": P_FIXED} if arm == "iid_p25" else None),
              "mask_kinds": MASK_KINDS, "levels": LEVELS, "curve_levels": CURVE_LEVELS,
              "n_masks": N_MASKS, "eval_mask_seed": EVAL_MASK_SEED, "dataset": dataset_of(name)}
    record = make_record(EXPERIMENT, rid, config, metrics, sessions={"session": [name]},
                         splits={name: session["splits"]}, timings=timings, extra=extra)
    path = write_record(record, out_dir)
    if arm != "subset":
        clean = cell_value(record, "frozen", "velocity", "clean", 0.0)
        primary = cell_value(record, "frozen", "velocity", "iid", 0.25)
        print(f"{rid}: frozen velocity R² clean {clean:+.3f}, 25% iid missing {primary:+.3f} -> {path}", flush=True)
    else:
        print(f"{rid}: subset ceilings written -> {path}", flush=True)
    return path


# --------------------------------------------------------------------------------------------
# Session selection (neural-only inclusion rule)
# --------------------------------------------------------------------------------------------

def committed_sessions():
    return json.loads(SESSIONS_PATH.read_text())


def candidates():
    """{dataset: [names]}: Perich CO sessions of C and M (committed list), Indy dev, Loco."""
    roles = session_roles()
    if roles is None:
        raise FileNotFoundError("experiments/nov23/session_roles.json is missing")
    lockbox = set(roles["indy"]["lockbox"])
    return {"perich": list(committed_sessions()["candidates"]["perich"]),
            "indy": [n for n in roles["indy"]["dev"] if n not in lockbox],
            "loco": list(roles["loco"]["replication"])}


def inclusion(session):
    n_units = int(session["X"]["train"].shape[1])
    info = session.get("raw_info", {})
    gaps = [g for g in info.get("clock_gaps_s", []) if g[1] - g[0] > MAX_CLOCK_GAP_S]
    silent = info.get("longest_silent_run_s")   # reported by the Perich loader only
    reasons = ([f"{n_units} units < {MIN_UNITS}"] if n_units < MIN_UNITS else []) + \
              ([f"clock gaps > {MAX_CLOCK_GAP_S} s: {gaps}"] if gaps else []) + \
              ([f"silent run {silent:.1f} s > {MAX_SILENT_RUN_S} s"] if silent and silent > MAX_SILENT_RUN_S else [])
    return {"n_units": n_units, "n_electrodes": int(len(np.unique(session["columns"]["channel"]))),
            "included": not reasons, "reasons": reasons}


def select(out_dir):
    """Apply the inclusion rule to every candidate (fills the cache); write selection.json."""
    rows, missing = {}, []
    for dataset, names in candidates().items():
        for name in names:
            try:
                rows[name] = {"dataset": dataset, **inclusion(get_session(name, PREP))}
            except FileNotFoundError as err:
                missing.append(name)
                print(f"[missing] {name}: {err}", flush=True)
                continue
            r = rows[name]
            print(f"{name:<26}{r['n_units']:5d} units {r['n_electrodes']:4d} electrodes  "
                  f"{'INCLUDED' if r['included'] else 'excluded: ' + '; '.join(r['reasons'])}", flush=True)
    expected = set(committed_sessions()["expected_included"]["perich"])
    got = {n for n, r in rows.items() if r["dataset"] == "perich" and r["included"]}
    mismatch = {"expected_not_included": sorted(expected - got), "included_not_expected": sorted(got - expected)}
    forecast = {n for v in forecast_included().values() for n in v}
    every = {n for n, r in rows.items() if r["included"]}
    sbatch_note = ("selection equals the forecast: scripts/nersc/ws4_masking.sbatch is valid as committed"
                   if every == forecast else
                   f"selection differs from the forecast (excluded: {sorted(forecast - every)}, "
                   f"extra: {sorted(every - forecast)}); regenerate the commands from selection.json")
    print(sbatch_note, flush=True)
    out = {"rule": {"min_units": MIN_UNITS, "max_clock_gap_s": MAX_CLOCK_GAP_S,
                    "max_silent_run_s": MAX_SILENT_RUN_S, "prep": PREP.key_dict()},
           "sessions": rows, "missing": missing, "perich_mismatch_vs_committed": mismatch,
           "sbatch_note": sbatch_note,
           "included": {d: [n for n, r in rows.items() if r["dataset"] == d and r["included"]] for d in DATASETS}}
    path = Path(out_dir) / EXPERIMENT / "selection.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print({d: len(v) for d, v in out["included"].items()}, "included ->", path)
    if missing or any(mismatch.values()):
        print(f"WARNING: missing files {missing} / Perich selection differs from the committed "
              f"forecast {mismatch}. Do not launch before this is understood.", flush=True)
    return out


def forecast_included():
    """Committed Perich forecast + every Indy dev / Loco candidate (all have >100 units)."""
    c = candidates()
    return {"perich": list(committed_sessions()["expected_included"]["perich"]),
            "indy": c["indy"], "loco": c["loco"]}


def commands(out_dir, seeds=SEEDS, arms=ARMS, forecast=False):
    """
    One command per (included session, arm, seed); Perich first (primary), then Loco, Indy.
    ``forecast`` uses the committed forecast instead of selection.json (every ``run`` re-checks
    the rule, so a forecast session that fails it writes no record).
    """
    if forecast:
        included = forecast_included()
    else:
        path = Path(out_dir) / EXPERIMENT / "selection.json"
        if not path.exists():
            raise FileNotFoundError(f"run `ws4_masking.py select --out {out_dir}` first ({path})")
        sel = json.loads(path.read_text())
        if sel["missing"] or any(sel["perich_mismatch_vs_committed"].values()):
            raise RuntimeError(f"selection is incomplete or differs from the committed forecast: {path}")
        included = sel["included"]
    cmds = []
    for dataset in ("perich", "loco", "indy"):
        for name in included[dataset]:
            for arm in arms:
                for seed in seeds:
                    cmds.append(f"uv run --extra dca python experiments/nov23/ws4_masking.py run "
                                f"--session {name} --arm {arm} --seed {seed} --device cuda --out {out_dir}")
    return cmds


# --------------------------------------------------------------------------------------------
# Summary: the pre-registered decision rule
# --------------------------------------------------------------------------------------------

def _score(entry, readout, target):
    if readout == "bound":
        return entry["bound"]
    value = entry.get(readout)
    return float("nan") if value is None else value[target]["r2_mean"]   # readout absent -> skipped


def cell_value(record, readout, target, kind, level):
    """Mean over evaluation masks of one readout at (kind, level) for one record."""
    rows = [e for e in record["metrics"].get("evaluations", record["metrics"].get("subset", []))
            if e["kind"] == kind and np.isclose(e["level"], level)]
    return float(np.mean([_score(e, readout, target) for e in rows])) if rows else float("nan")


def session_means(records, readout, target, kind, level):
    """{dataset: {arm: {session: seed-mean value}}} and the seed counts."""
    vals = {}
    for r in records:
        v = cell_value(r, readout, target, kind, level)
        if np.isnan(v):
            continue
        d, arm, name = r["config"]["dataset"], r["config"]["arm"], r["sessions"]["session"][0]
        vals.setdefault(d, {}).setdefault(arm, {}).setdefault(name, []).append(v)
    means = {d: {a: {s: float(np.mean(v)) for s, v in by_s.items()} for a, by_s in by_a.items()}
             for d, by_a in vals.items()}
    counts = {d: {a: {s: len(v) for s, v in by_s.items()} for a, by_s in by_a.items()} for d, by_a in vals.items()}
    return means, counts


def decision(gaps):
    """Delta > 0 in >= 75% of sessions AND two-sided Wilcoxon p < 0.05 (only with >= 10 sessions)."""
    from scipy.stats import binomtest, wilcoxon
    gaps = np.asarray(list(gaps), dtype=float)
    n = len(gaps)
    n_pos, n_neg = int((gaps > 0).sum()), int((gaps < 0).sum())
    out = {"n_sessions": n, "n_positive": n_pos, "n_negative": n_neg,
           "fraction_positive": float(n_pos / n) if n else float("nan"),
           "mean_gap": float(gaps.mean()) if n else float("nan"),
           "median_gap": float(np.median(gaps)) if n else float("nan"),
           "sign_test_p": float(binomtest(n_pos, n_pos + n_neg, 0.5).pvalue) if n_pos + n_neg else float("nan"),
           "wilcoxon_p": None, "verdict": None}
    if n < MIN_SESSIONS_WILCOXON:
        out["verdict_note"] = f"needs >= {MIN_SESSIONS_WILCOXON} sessions for the Wilcoxon test"
        return out
    out["wilcoxon_p"] = float(wilcoxon(gaps, alternative="two-sided").pvalue) if n_pos + n_neg else 1.0
    out["verdict"] = bool(out["fraction_positive"] >= DECISION_FRACTION and out["wilcoxon_p"] < DECISION_ALPHA)
    return out


# (name, readout, target, mask kind, level, arm A, arm B): Delta = A - B, sessions paired.
COMPARISONS = {
    "primary": [("iid_vs_none_frozen_vel_iid25", "frozen", "velocity", "iid", 0.25, "iid", "none")],
    "secondary": [
        ("grouped_vs_none_frozen_vel_grouped25", "frozen", "velocity", "grouped", 0.25, "grouped", "none"),
        ("grouped_vs_iid_frozen_vel_grouped25", "frozen", "velocity", "grouped", 0.25, "grouped", "iid"),
        ("iid_vs_none_clean_vel", "frozen", "velocity", "clean", 0.0, "iid", "none"),
        ("iid_vs_none_frozen_vel_iid10", "frozen", "velocity", "iid", 0.10, "iid", "none"),
        ("iid_vs_none_frozen_vel_iid50", "frozen", "velocity", "iid", 0.50, "iid", "none"),
        ("iid_vs_none_refit_vel_iid25", "refit", "velocity", "iid", 0.25, "iid", "none"),
        ("iid_vs_none_bound_iid25", "bound", None, "iid", 0.25, "iid", "none"),
        ("iid_vs_none_frozen_pos_iid25", "frozen", "position_restandardized", "iid", 0.25, "iid", "none"),
        ("iid_vs_none_frozen_lag0_vel_iid25", "frozen_lag0", "velocity", "iid", 0.25, "iid", "none"),
        ("iid_p25_vs_iid_frozen_vel_iid25", "frozen", "velocity", "iid", 0.25, "iid_p25", "iid"),
    ],
}


def compare(records, name, readout, target, kind, level, arm_a, arm_b):
    means, _ = session_means(records, readout, target, kind, level)
    out = {}
    for d in DATASETS:
        a, b = means.get(d, {}).get(arm_a, {}), means.get(d, {}).get(arm_b, {})
        common = sorted(set(a) & set(b))
        if common:
            gaps = {s: a[s] - b[s] for s in common}
            out[d] = {**decision(gaps.values()), "gaps": gaps}
    return out


def curves(records):
    """Session-mean readouts vs fraction missing, per dataset, arm and mask kind (for figures)."""
    out = {}
    grid = [("clean", 0.0)] + [(k, lv) for k in MASK_KINDS for lv in LEVELS] + [("iid", lv) for lv in CURVE_LEVELS]
    for readout, target in (("frozen", "velocity"), ("frozen_lag0", "velocity"), ("refit", "velocity"), ("bound", None)):
        key = f"{readout}_{target}" if target else readout
        for kind, level in grid + [("subset", lv) for lv in SUBSET_LEVELS]:
            means, _ = session_means(records, readout, target, kind, level)
            for d, by_arm in means.items():
                for arm, by_s in by_arm.items():
                    vals = np.asarray(list(by_s.values()))
                    out.setdefault(key, {}).setdefault(d, {}).setdefault(arm, []).append(
                        {"kind": kind, "level": level, "n_sessions": int(len(vals)),
                         "mean": float(vals.mean()), "sem": float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else None,
                         # Robust to one numerically broken session (Loco's loco_20170216_02); figure E plots these.
                         "median": float(np.median(vals)), "q25": float(np.percentile(vals, 25)),
                         "q75": float(np.percentile(vals, 75))})
    return out


def summarize_records(records):
    result = {block: {name: compare(records, name, *spec) for name, *spec in specs}
              for block, specs in COMPARISONS.items()}
    primary = result["primary"]["iid_vs_none_frozen_vel_iid25"]
    verdicts = {d: primary.get(d, {}).get("verdict") for d in DATASETS}
    if verdicts["perich"] is None:
        reading = "primary (Perich) not computable yet"
    elif verdicts["perich"]:
        others = [d for d in ("indy", "loco") if verdicts[d]]
        reading = ("SUPPORTED on Perich: dropout training improves frozen-decoder robustness to 25% "
                   f"iid missing units; replicated on {others or 'neither Sabes dataset'}")
    else:
        reading = ("NOT supported on Perich: dropout training does not improve frozen-decoder "
                   "robustness to 25% iid missing units by the pre-registered rule")
    _, counts = session_means(records, "frozen", "velocity", "clean", 0.0)
    incomplete = {d: {a: sorted(s for s, k in by_s.items() if k < len(SEEDS)) for a, by_s in by_a.items()}
                  for d, by_a in counts.items()}
    return {"comparisons": result, "primary_verdicts": verdicts, "reading": reading,
            "curves": curves(records),
            "incomplete": {d: {a: s for a, s in v.items() if s} for d, v in incomplete.items()}}


def _fmt_p(p):
    return "—" if p is None or (isinstance(p, float) and np.isnan(p)) else f"{p:.4f}"


def print_summary(summary):
    for block in ("primary", "secondary"):
        print(f"\n### WS4 {block}")
        print("| comparison | dataset | sessions | Δ>0 | frac | mean Δ | median Δ | sign p | Wilcoxon p | verdict |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for name, by_d in summary["comparisons"][block].items():
            for d, c in by_d.items():
                verdict = {True: "SUPPORTED", False: "not supported", None: "n/a"}[c["verdict"]]
                print(f"| {name} | {d} | {c['n_sessions']} | {c['n_positive']} | {c['fraction_positive']:.2f} | "
                      f"{c['mean_gap']:+.4f} | {c['median_gap']:+.4f} | {_fmt_p(c['sign_test_p'])} | "
                      f"{_fmt_p(c['wilcoxon_p'])} | {verdict} |")
    print(f"\nReading: {summary['reading']}")
    if any(summary["incomplete"].values()):
        print(f"Sessions with fewer than {len(SEEDS)} seeds: {summary['incomplete']}")


def summarize(out_dir):
    records = load_records(out_dir, EXPERIMENT)
    if not records:
        print(f"No {EXPERIMENT} records under {out_dir}")
        return None
    summary = summarize_records(records)
    print_summary(summary)
    path = Path(out_dir) / f"{EXPERIMENT}_summary.json"
    path.write_text(json.dumps(summary, indent=1, default=float))
    print(f"\nwrote {path}")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="WS4 within-session masking robustness")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--session", required=True)
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=str(REPO_ROOT / "results" / "nov23"))
    p.add_argument("--no-dca-init", action="store_true", help="debug only (not the benchmark recipe)")
    p.add_argument("--ignore-inclusion", action="store_true", help="debug only: run an excluded session")
    p = sub.add_parser("select")
    p.add_argument("--out", default=str(REPO_ROOT / "results" / "nov23"))
    p = sub.add_parser("commands")
    p.add_argument("--out", default="results/nov23")
    p.add_argument("--path", required=True)
    p.add_argument("--forecast", action="store_true",
                   help="use the committed forecast instead of selection.json")
    p = sub.add_parser("summarize")
    p.add_argument("--out", default=str(REPO_ROOT / "results" / "nov23"))
    args = parser.parse_args(argv)

    if args.cmd == "select":
        select(args.out)
    elif args.cmd == "commands":
        cmds = commands(args.out, forecast=args.forecast)
        Path(args.path).write_text(
            "# WS4 masking: every included session x arm x seed. Generated by\n"
            f"# python experiments/nov23/ws4_masking.py commands --out {args.out} --path {args.path}"
            f"{' --forecast' if args.forecast else ''}\n"
            + "\n".join(cmds) + "\n")
        print(f"wrote {len(cmds)} commands to {args.path}")
    elif args.cmd == "summarize":
        summarize(args.out)
    else:
        from cpic.utils.helpers import resolve_device
        device = resolve_device(args.device)
        t0 = time.perf_counter()
        session = get_session(args.session, PREP)
        print(f"loaded {args.session} in {time.perf_counter() - t0:.1f}s", flush=True)
        run(args.session, args.arm, args.seed, device, args.out, use_dca=not args.no_dca_init,
            session=session, ignore_inclusion=args.ignore_inclusion)


if __name__ == "__main__":
    main()
