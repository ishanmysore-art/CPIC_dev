"""
WS1 baselines: does the CPIC objective matter for cross-session transfer, or does the physical
electrode correspondence do the work?  (Pre-registration: experiments/nov23/PREREG.md section 1.
Design and rationale: experiments/nov23/ws1/DESIGN.md.)

Setting = the Nov 9 electrode-space protocol (experiments/cross_session/transfer_sessions.py):
    - the source's train-split 0.5 Hz electrode set defines the coordinates (columns);
    - the target uses the same columns, centered with ITS OWN train-split means
      ("normalization adaptation", unlabeled);
    - electrodes silent in the target are exactly 0 after centering (zero-fill in a known,
      fixed coordinate). No availability indicators anywhere.

Every arm is a map from electrodes to a representation, fit on the SOURCE train split from
neural data only, then applied to the target:

    arm    zero_shot                                 refined (neural-only, where defined)
    cpic   CPIC benchmark source model on target    read-in refined vs the frozen source critic
    cpc    CPIC with beta = 0 (no compression)      same refinement with its own frozen critic
    dca    DCA (d=32, T=4) projection               DCA refit on target, Procrustes onto zero-shot
    cebra  CEBRA-Time source model on target        CEBRA-Time refit on target, Procrustes onto zero-shot
    pca    PCA (d=32)                               PCA refit on target, Procrustes onto zero-shot
    fa     FA (d=32) source posterior on target     FA stabilizer (Degenhart et al. 2020)
    raw    the electrodes themselves                (none: there is no representation to adapt)

"Procrustes onto zero-shot": the target-only model's latents on the target TRAIN split are
rotated (orthogonal map + mean shift) to best match the zero-shot latents of the same bins.
Both sides are computed from target neural data only, so it is unlabeled.

Readouts (behavior enters ONLY here, after every representation is frozen):
    frozen_source_decoder  linear decoders fit on SOURCE train latents, scored on TARGET test
                           latents: velocity (PRIMARY), position re-standardized with each
                           session's own train stats, raw position
    refit_probe            decoders refit on the target's own latents (representation content)
Both use window 3 and offsets 5/10/15 bins (transfer_common).

One record per (target, arm, seed): <out>/ws1_baselines/<source>__<target>__<arm>__seed<k>.json
(cpic.results schema). Existing records are skipped, so a resubmitted array is safe.

    PYTHONPATH=src python experiments/nov23/ws1_baselines.py --target indy_20160624_03 --seed 0
    PYTHONPATH=src python experiments/nov23/ws1_baselines.py --summarize results/nov23
    PYTHONPATH=src python experiments/nov23/ws1_baselines.py --make-commands scripts/nersc/ws1_baselines_commands.txt
"""

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experiments" / "cross_session"))  # transfer_common

from cpic.evaluation import cursor_velocity, encode, fit_procrustes, apply_procrustes  # noqa: E402
from cpic.exp_utils.registry import PrepConfig, column_names, get_session, session_roles  # noqa: E402
from cpic.multisession import (BENCHMARK, fit_readin, fit_standard, seed_everything,  # noqa: E402
                               transformed_encoder_state)
from cpic.results import make_record, result_exists, write_record, load_records  # noqa: E402
from transfer_common import fit_source_decoders, refit_probes, score_decoders  # noqa: E402

EXPERIMENT = "ws1_baselines"
DEFAULT_SOURCE = "indy_20160627_01"
MIN_RATE_HZ = 0.5
SEGMENTS = ("train", "test")
PRIMARY = "velocity"
SECONDARY_READOUT = "position_restandardized"
SEEDS = (0, 1, 2)

ARMS = ("cpic", "cpc", "dca", "cebra", "pca", "fa", "raw")
BASELINES = ("cpc", "dca", "cebra", "pca", "fa", "raw")
REFERENCE_BASELINES = ("raw", "pca", "fa")   # PREREG section 1: the "electrode correspondence" test

# Latent dimension and timescale shared by every learned representation (= CPIC benchmark).
D_LATENT = BENCHMARK["ydim"]
T_WINDOW = BENCHMARK["T"]

# CEBRA-Time hyperparameters, fixed a priori (CEBRA paper defaults for neural data, except the
# time offset, set to CPIC's T so both objectives look the same distance ahead). No tuning.
CEBRA_PARAMS = {"model_architecture": "offset10-model", "batch_size": 512, "learning_rate": 3e-4,
                "temperature": 1.0, "output_dimension": D_LATENT, "max_iterations": 5000,
                "distance": "cosine", "conditional": "time", "time_offsets": T_WINDOW,
                "verbose": False}

# FA stabilizer (Degenhart et al. 2020): fraction of usable electrodes kept as "stable", and
# how many electrodes to drop per iteration. Fixed a priori, never tuned on behavior.
FA_STABLE_FRACTION = 0.5
FA_DROP_PER_ITER = 1

# Decision rule (PREREG section 1 and section 0.6).
DECISION_FRACTION = 0.75
DECISION_ALPHA = 0.05
MIN_SESSIONS_WILCOXON = 10


class ArmUnavailable(RuntimeError):
    """An optional package an arm needs is not installed; the arm is skipped, not faked."""


def optional_module(name):
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


# --------------------------------------------------------------------------------------------
# Data: the Nov 9 electrode protocol on top of the registry's fixed coordinates
# --------------------------------------------------------------------------------------------

def behavior_targets(session, bin_width_s):
    """Velocity, raw position and position re-standardized with this session's train stats."""
    pos = {s: np.asarray(session["Y"][s]["cursor_pos"], dtype=np.float64) for s in SEGMENTS}
    mu, sd = pos["train"].mean(axis=0), pos["train"].std(axis=0)
    return {"velocity": {s: cursor_velocity(p, bin_width_s) for s, p in pos.items()},
            "position_restandardized": {s: (p - mu) / sd for s, p in pos.items()},
            "position_raw": pos}


def prepare_pair(source, target, min_rate_hz=MIN_RATE_HZ):
    """
    Restrict two fixed-coordinate electrode sessions (registry output) to the source's active
    electrodes. Both are already centered with their OWN train means by the registry, and
    preprocessing is per column, so this equals the Nov 9 run_pair inputs (X_a and X_b).
    """
    if column_names(source) != column_names(target):
        raise ValueError("Electrode columns of the two sessions do not refer to the same channels")
    keep = np.asarray(source["train_rate_hz"]) >= min_rate_hz
    bin_width_s = source["cfg"]["bin_width_s"]
    X_src = {s: np.asarray(source["X"][s][:, keep], dtype=np.float32) for s in SEGMENTS}
    X_tgt = {s: np.asarray(target["X"][s][:, keep], dtype=np.float32) for s in SEGMENTS}
    silent = np.asarray(target["train_rate_hz"])[keep] == 0
    return {
        "X_src": X_src, "X_tgt": X_tgt, "keep": keep,
        "Y_src": behavior_targets(source, bin_width_s), "Y_tgt": behavior_targets(target, bin_width_s),
        "n_electrodes": {"region": int(len(keep)), "source_kept": int(keep.sum()),
                         "silent_in_target_train": int(silent.sum())},
    }


# --------------------------------------------------------------------------------------------
# Linear-algebra helpers (PCA/FA/Procrustes), all neural-only
# --------------------------------------------------------------------------------------------

def orthogonal_procrustes(A, B):
    """Orthogonal O minimizing ||A O - B||_F (no translation; used on FA loadings)."""
    U, _, Vt = np.linalg.svd(A.T @ B)
    return U @ Vt


def procrustes_onto(Z_from, Z_to):
    """Orthogonal map + mean shift taking Z_from["train"] onto Z_to["train"] (same bins)."""
    fit = fit_procrustes(np.asarray(Z_from["train"], np.float64), np.asarray(Z_to["train"], np.float64))
    return {s: apply_procrustes(np.asarray(Z_from[s], np.float64), fit) for s in SEGMENTS}


def fit_pca(X_train, d):
    from sklearn.decomposition import PCA
    pca = PCA(n_components=d, svd_solver="full").fit(X_train)
    return lambda X: (np.asarray(X, np.float64) - pca.mean_) @ pca.components_.T


def fit_fa(X_train, d, seed):
    """
    Factor analysis on the electrodes that are active in this split; inactive (zero-variance,
    e.g. target-silent) electrodes get zero loadings and zero precision, i.e. they are ignored.
    """
    from sklearn.decomposition import FactorAnalysis
    X_train = np.asarray(X_train, np.float64)
    active = X_train.var(axis=0) > 0
    fa = FactorAnalysis(n_components=d, random_state=seed).fit(X_train[:, active])
    p = X_train.shape[1]
    L = np.zeros((p, d))
    L[active] = fa.components_.T
    psi_inv = np.zeros(p)
    psi_inv[active] = 1.0 / fa.noise_variance_
    mean = np.zeros(p)
    mean[active] = fa.mean_
    return {"L": L, "psi_inv": psi_inv, "mean": mean, "active": active}


def fa_posterior(fa, X):
    """E[z | x] = (I + L' Psi^-1 L)^-1 L' Psi^-1 (x - mean), one row per bin."""
    LtPi = fa["L"].T * fa["psi_inv"]
    M = np.eye(fa["L"].shape[1]) + LtPi @ fa["L"]
    return np.linalg.solve(M, LtPi @ (np.asarray(X, np.float64) - fa["mean"]).T).T


def stabilizer_alignment(L_src, L_tgt, candidates, n_stable, drop_per_iter=FA_DROP_PER_ITER):
    """
    Degenhart et al. 2020 stable-electrode selection. Starting from every candidate electrode:
    Procrustes-align the target loadings to the source loadings on the current set, measure
    each electrode's loading-row mismatch, drop the worst, repeat until ``n_stable`` remain.
    Returns the stable electrodes and the final rotation O (target latents -> source axes).
    """
    stable = np.flatnonzero(candidates)
    n_stable = int(min(max(n_stable, L_src.shape[1]), len(stable)))
    while True:
        O = orthogonal_procrustes(L_tgt[stable], L_src[stable])
        if len(stable) <= n_stable:
            return stable, O
        mismatch = np.linalg.norm(L_tgt[stable] @ O - L_src[stable], axis=1)
        n_drop = min(drop_per_iter, len(stable) - n_stable)
        stable = np.sort(stable[np.argsort(mismatch)[:len(stable) - n_drop]])


# --------------------------------------------------------------------------------------------
# Arms. Each returns {"source": Z_src, "variants": {name: {"Z": Z, ...}}, "extra": {...}}
# where every Z is {"train": array, "test": array}.
# --------------------------------------------------------------------------------------------

def _encode_all(model, X):
    return {s: encode(model, X[s]) for s in SEGMENTS}


def _critic_arm(data, device, seed, cfg, use_dca):
    """CPIC (or CPC when cfg['beta'] == 0): zero-shot and critic-refined, as in run_pair."""
    from cpic.identifiability import critic_bound_under_transform
    if use_dca and optional_module("dca") is None:
        raise ArmUnavailable("the CPIC benchmark recipe uses DCA initialization; install the dca "
                             "extra (uv sync --extra dca) or pass --no-dca-init (debug only)")
    X_src, X_tgt = data["X_src"], data["X_tgt"]
    t0 = time.perf_counter()
    source = fit_standard(X_src["train"], device, seed, cfg, use_dca=use_dca)
    t_source = time.perf_counter() - t0
    init_state = transformed_encoder_state(source.encoder)
    t0 = time.perf_counter()
    refined, history = fit_readin(X_tgt["train"], device, seed, "pretrained",
                                  source_critic=source.critic, cfg=cfg, init_encoder_state=init_state)
    t_refine = time.perf_counter() - t0

    def bound(model):
        return critic_bound_under_transform(model, X_tgt["test"], critic=source.critic,
                                            batch_size=cfg["batch_size"], seed=seed)
    W, W0 = refined.encoder._mean.weight.detach(), init_state["_mean.weight"].to(refined.encoder._mean.weight.device)
    return {
        "source": _encode_all(source, X_src),
        "variants": {
            "zero_shot": {"Z": _encode_all(source, X_tgt),
                          "bound_source_critic_test_mean_latent": bound(source)},
            "refined": {"Z": _encode_all(refined, X_tgt),
                        "refinement": "read-in initialized at the source encoder, trained on unlabeled "
                                      "target train data against the frozen source critic",
                        "bound_source_critic_test_mean_latent": bound(refined),
                        "relative_change_from_init": float((W - W0).norm() / W0.norm())},
        },
        "extra": {"refine_history": history,
                  "source_bound_test_mean_latent": critic_bound_under_transform(
                      source, X_src["test"], batch_size=cfg["batch_size"], seed=seed)},
        "timings": {"source_fit_s": t_source, "refine_s": t_refine},
    }


def arm_cpic(data, device, seed, cfg, use_dca, options):
    return _critic_arm(data, device, seed, cfg, use_dca)


def arm_cpc(data, device, seed, cfg, use_dca, options):
    return _critic_arm(data, device, seed, dict(cfg, beta=0.0), use_dca)


def _refit_and_procrustes(fit_map, X_tgt, Z_zero):
    """Refit the representation on target train alone; rotate it onto the zero-shot latents."""
    project = fit_map(X_tgt["train"])
    Z_own = {s: project(X_tgt[s]) for s in SEGMENTS}
    return procrustes_onto(Z_own, Z_zero)


PROCRUSTES_REFINEMENT = ("representation refit on unlabeled target train data, then orthogonal "
                         "Procrustes (+ mean shift) onto the zero-shot latents of the same bins")


def arm_dca(data, device, seed, cfg, use_dca, options):
    if optional_module("dca") is None:
        raise ArmUnavailable("the dca package (DynamicalComponentsAnalysis) is not importable; "
                             "install the dca extra (uv sync --extra dca)")
    from cpic.utils.helpers import DCA_init
    X_src, X_tgt = data["X_src"], data["X_tgt"]

    def fit_map(X_train):
        V = DCA_init(np.asarray(X_train, np.float64), T=cfg["T"], d=cfg["ydim"],
                     n_init=cfg["n_init_dca"], rng_or_seed=seed)
        return lambda X: np.asarray(X, np.float64) @ V

    t0 = time.perf_counter()
    project = fit_map(X_src["train"])
    t_source = time.perf_counter() - t0
    Z_zero = {s: project(X_tgt[s]) for s in SEGMENTS}
    t0 = time.perf_counter()
    Z_ref = _refit_and_procrustes(fit_map, X_tgt, Z_zero)
    return {"source": {s: project(X_src[s]) for s in SEGMENTS},
            "variants": {"zero_shot": {"Z": Z_zero},
                         "refined": {"Z": Z_ref, "refinement": PROCRUSTES_REFINEMENT}},
            "extra": {"dca": {"d": cfg["ydim"], "T": cfg["T"], "n_init": cfg["n_init_dca"]}},
            "timings": {"source_fit_s": t_source, "refine_s": time.perf_counter() - t0}}


def arm_cebra(data, device, seed, cfg, use_dca, options):
    cebra = optional_module("cebra")
    if cebra is None:
        raise ArmUnavailable("the cebra package is not importable; install the cebra extra "
                             "(uv sync --extra cebra)")
    # Latent size and time offset follow the shared model config (32 and T=4 in the benchmark).
    params = dict(CEBRA_PARAMS, output_dimension=cfg["ydim"], time_offsets=cfg["T"],
                  **(options.get("cebra") or {}))
    X_src, X_tgt = data["X_src"], data["X_tgt"]

    def fit_map(X_train):
        seed_everything(seed)
        model = cebra.CEBRA(device=str(device), **params)
        model.fit(np.asarray(X_train, np.float32))
        return lambda X: np.asarray(model.transform(np.asarray(X, np.float32)), np.float64)

    t0 = time.perf_counter()
    project = fit_map(X_src["train"])
    t_source = time.perf_counter() - t0
    Z_zero = {s: project(X_tgt[s]) for s in SEGMENTS}
    t0 = time.perf_counter()
    Z_ref = _refit_and_procrustes(fit_map, X_tgt, Z_zero)
    return {"source": {s: project(X_src[s]) for s in SEGMENTS},
            "variants": {"zero_shot": {"Z": Z_zero},
                         "refined": {"Z": Z_ref, "refinement": PROCRUSTES_REFINEMENT}},
            "extra": {"cebra_params": params, "cebra_version": getattr(cebra, "__version__", None)},
            "timings": {"source_fit_s": t_source, "refine_s": time.perf_counter() - t0}}


def arm_pca(data, device, seed, cfg, use_dca, options):
    X_src, X_tgt = data["X_src"], data["X_tgt"]
    fit_map = lambda X_train: fit_pca(X_train, cfg["ydim"])  # noqa: E731
    project = fit_map(X_src["train"])
    Z_zero = {s: project(X_tgt[s]) for s in SEGMENTS}
    return {"source": {s: project(X_src[s]) for s in SEGMENTS},
            "variants": {"zero_shot": {"Z": Z_zero},
                         "refined": {"Z": _refit_and_procrustes(fit_map, X_tgt, Z_zero),
                                     "refinement": PROCRUSTES_REFINEMENT}},
            "extra": {}, "timings": {}}


def arm_fa(data, device, seed, cfg, use_dca, options):
    X_src, X_tgt = data["X_src"], data["X_tgt"]
    d = cfg["ydim"]
    fraction = options.get("fa_stable_fraction", FA_STABLE_FRACTION)
    fa_src = fit_fa(X_src["train"], d, seed)
    fa_tgt = fit_fa(X_tgt["train"], d, seed)
    candidates = fa_src["active"] & fa_tgt["active"]
    n_stable = int(np.ceil(fraction * candidates.sum()))
    stable, O = stabilizer_alignment(fa_src["L"], fa_tgt["L"], candidates, n_stable)
    return {
        "source": {s: fa_posterior(fa_src, X_src[s]) for s in SEGMENTS},
        "variants": {
            "zero_shot": {"Z": {s: fa_posterior(fa_src, X_tgt[s]) for s in SEGMENTS}},
            "refined": {"Z": {s: fa_posterior(fa_tgt, X_tgt[s]) @ O for s in SEGMENTS},
                        "refinement": "FA stabilizer (Degenhart et al. 2020): FA refit on unlabeled "
                                      "target train data, loadings Procrustes-aligned to the source "
                                      "loadings on iteratively selected stable electrodes"},
        },
        "extra": {"fa_stable_fraction": fraction, "n_candidates": int(candidates.sum()),
                  "n_stable": int(len(stable)), "stable_electrodes": stable.tolist()},
        "timings": {},
    }


def arm_raw(data, device, seed, cfg, use_dca, options):
    X_src, X_tgt = data["X_src"], data["X_tgt"]
    as64 = lambda X: {s: np.asarray(X[s], np.float64) for s in SEGMENTS}  # noqa: E731
    return {"source": as64(X_src), "variants": {"zero_shot": {"Z": as64(X_tgt)}},
            "extra": {}, "timings": {}}


ARM_FUNCTIONS = {"cpic": arm_cpic, "cpc": arm_cpc, "dca": arm_dca, "cebra": arm_cebra,
                 "pca": arm_pca, "fa": arm_fa, "raw": arm_raw}


# --------------------------------------------------------------------------------------------
# Readouts and records
# --------------------------------------------------------------------------------------------

def readouts(arm_out, data):
    """Frozen source decoders (fit on this arm's SOURCE latents) and refit probes, per variant."""
    decoders = fit_source_decoders(arm_out["source"]["train"],
                                   {k: v["train"] for k, v in data["Y_src"].items()})
    test_targets = {k: v["test"] for k, v in data["Y_tgt"].items()}
    variants = {}
    for name, variant in arm_out["variants"].items():
        Z = variant["Z"]
        if not all(np.all(np.isfinite(Z[s])) for s in SEGMENTS):
            raise FloatingPointError(f"non-finite latents in variant {name!r}")
        variants[name] = {"frozen_source_decoder": score_decoders(decoders, Z["test"], test_targets),
                          "refit_probe": refit_probes(Z, data["Y_tgt"]),
                          "latent_dim": int(Z["test"].shape[1]),
                          **{k: v for k, v in variant.items() if k != "Z"}}
    return {"variants": variants, "source_refit_probe": refit_probes(arm_out["source"], data["Y_src"])}


def run_id(source_name, target_name, arm, seed):
    return f"{source_name}__{target_name}__{arm}__seed{seed}"


def run_arm(arm, data, device, seed, cfg=BENCHMARK, use_dca=True, options=None):
    """Fit one arm on the source, apply it to the target, and compute every readout."""
    options = options or {}
    t0 = time.perf_counter()
    arm_out = ARM_FUNCTIONS[arm](data, device, seed, cfg, use_dca, options)
    t_arm = time.perf_counter() - t0
    t0 = time.perf_counter()
    metrics = readouts(arm_out, data)
    timings = {**arm_out.get("timings", {}), "arm_total_s": t_arm,
               "readout_s": time.perf_counter() - t0}
    return metrics, arm_out.get("extra", {}), timings


def run_target(source, target, arms, device, seed, out_dir, cfg=BENCHMARK, use_dca=True,
               options=None, prep=None):
    """
    Every requested arm for one (source, target, seed); one record per arm. Returns
    {arm: path or skip reason}. Arms whose record exists are not rerun.
    """
    data = prepare_pair(source, target)
    outcome = {}
    for arm in arms:
        rid = run_id(source["name"], target["name"], arm, seed)
        if result_exists(out_dir, EXPERIMENT, rid):
            outcome[arm] = "exists"
            print(f"[skip] {rid}: record exists", flush=True)
            continue
        try:
            metrics, extra, timings = run_arm(arm, data, device, seed, cfg, use_dca, options)
        except ArmUnavailable as err:
            outcome[arm] = f"unavailable: {err}"
            print(f"[skip] {rid}: arm '{arm}' unavailable: {err}", flush=True)
            continue
        config = {"arm": arm, "seed": int(seed), "device": str(device), "model_cfg": cfg,
                  "use_dca_init": bool(use_dca), "min_rate_hz": MIN_RATE_HZ,
                  "prep": prep, "options": options or {}}
        metrics.update({"n_electrodes": data["n_electrodes"], "primary_readout": PRIMARY})
        record = make_record(EXPERIMENT, rid, config, metrics,
                             sessions={"source": [source["name"]], "target": [target["name"]]},
                             splits={"source": source["splits"], "target": target["splits"]},
                             timings=timings, extra=extra)
        path = write_record(record, out_dir)
        outcome[arm] = str(path)
        zs = metrics["variants"]["zero_shot"]["frozen_source_decoder"][PRIMARY]["r2_mean"]
        ref = metrics["variants"].get("refined", {}).get("frozen_source_decoder", {}).get(PRIMARY, {})
        print(f"{rid}: frozen velocity R² zero-shot {zs:+.3f}"
              + (f", refined {ref['r2_mean']:+.3f}" if ref else "") + f" -> {path}", flush=True)
    return outcome


# --------------------------------------------------------------------------------------------
# Summary: PREREG section 1 decision rule
# --------------------------------------------------------------------------------------------

def session_table(records, readout=PRIMARY):
    """{arm: {variant: {target: seed-mean frozen-decoder R²}}} plus seed counts."""
    values, seeds = {}, {}
    for r in records:
        arm, target = r["config"]["arm"], r["sessions"]["target"][0]
        for variant, v in r["metrics"]["variants"].items():
            values.setdefault(arm, {}).setdefault(variant, {}).setdefault(target, []).append(
                v["frozen_source_decoder"][readout]["r2_mean"])
        seeds.setdefault(arm, {}).setdefault(target, set()).add(r["config"]["seed"])
    means = {a: {v: {t: float(np.mean(x)) for t, x in by_t.items()} for v, by_t in by_v.items()}
             for a, by_v in values.items()}
    return means, {a: {t: len(s) for t, s in by_t.items()} for a, by_t in seeds.items()}


def decision(gaps):
    """
    PREREG section 1: Delta > 0 in >= 75% of sessions AND two-sided Wilcoxon p < 0.05.
    Wilcoxon only with >= 10 sessions (section 0.6); below that the verdict is None.
    Ties (Delta == 0) count as not positive.
    """
    from scipy.stats import binomtest, wilcoxon
    gaps = np.asarray(list(gaps), dtype=float)
    n = len(gaps)
    n_pos, n_neg = int((gaps > 0).sum()), int((gaps < 0).sum())
    out = {"n_sessions": n, "n_positive": n_pos, "n_negative": n_neg,
           "fraction_positive": float(n_pos / n) if n else float("nan"),
           "mean_gap": float(gaps.mean()) if n else float("nan"),
           "median_gap": float(np.median(gaps)) if n else float("nan"),
           "sign_test_p": (float(binomtest(n_pos, n_pos + n_neg, 0.5).pvalue)
                           if n_pos + n_neg else float("nan")),
           "wilcoxon_p": None, "verdict": None}
    if n < MIN_SESSIONS_WILCOXON:
        out["verdict_note"] = f"needs >= {MIN_SESSIONS_WILCOXON} sessions for the Wilcoxon test"
        return out
    out["wilcoxon_p"] = float(wilcoxon(gaps, alternative="two-sided").pvalue) if n_pos + n_neg else 1.0
    out["verdict"] = bool(out["fraction_positive"] >= DECISION_FRACTION and out["wilcoxon_p"] < DECISION_ALPHA)
    return out


def paired_gaps(means, arm_a, variant_a, arm_b, variant_b):
    a = means.get(arm_a, {}).get(variant_a, {})
    b = means.get(arm_b, {}).get(variant_b, {})
    common = sorted(set(a) & set(b))
    return {t: a[t] - b[t] for t in common}


def summarize_records(records, readout=PRIMARY):
    means, n_seeds = session_table(records, readout)
    comparisons = {"primary": {}, "secondary_refined": {}, "exploratory": {}}
    for b in BASELINES:
        gaps = paired_gaps(means, "cpic", "zero_shot", b, "zero_shot")
        if gaps:
            comparisons["primary"][b] = {**decision(gaps.values()), "gaps": gaps}
        gaps = paired_gaps(means, "cpic", "refined", b, "refined")
        if gaps:
            comparisons["secondary_refined"][b] = {**decision(gaps.values()), "gaps": gaps}
    # Not pre-registered: the FA stabilizer is FA's published method, so also compare it with
    # CPIC zero-shot (both are neural-only; the stabilizer uses more target information).
    gaps = paired_gaps(means, "cpic", "zero_shot", "fa", "refined")
    if gaps:
        comparisons["exploratory"]["cpic_zero_shot_vs_fa_stabilizer"] = {**decision(gaps.values()), "gaps": gaps}
    gaps = paired_gaps(means, "cpic", "refined", "cpic", "zero_shot")
    if gaps:
        comparisons["exploratory"]["cpic_refined_vs_cpic_zero_shot"] = {**decision(gaps.values()), "gaps": gaps}

    ref = [comparisons["primary"].get(b, {}).get("verdict") for b in REFERENCE_BASELINES]
    if any(v is None for v in ref):
        conclusion = "not computable yet (needs every reference baseline with >= 10 sessions)"
    elif not any(ref):
        conclusion = ("CPIC zero-shot does not beat any reference baseline (raw, PCA, FA) by the "
                      "pre-registered rule: electrode correspondence, not the objective, carries "
                      "zero-shot transfer")
    else:
        conclusion = ("CPIC objective adds to zero-shot transfer over: "
                      + ", ".join(b for b, v in zip(REFERENCE_BASELINES, ref) if v))
    incomplete = {a: sorted(t for t, k in by_t.items() if k < len(SEEDS)) for a, by_t in n_seeds.items()}
    return {"readout": readout, "session_means": means, "n_seeds": n_seeds,
            "incomplete_sessions": {a: t for a, t in incomplete.items() if t},
            "comparisons": comparisons, "reference_conclusion": conclusion}


def _fmt_p(p):
    return "—" if p is None or (isinstance(p, float) and np.isnan(p)) else f"{p:.4f}"


def print_summary(summary):
    means = summary["session_means"]
    print(f"\n## WS1: frozen-decoder {summary['readout']} R² per target (seed means)")
    cols = [(a, v) for a in ARMS for v in ("zero_shot", "refined") if v in means.get(a, {})]
    targets = sorted({t for a, v in cols for t in means[a][v]})
    print("| target | " + " | ".join(f"{a} {v.replace('zero_shot', 'zs').replace('refined', 'ref')}"
                                      for a, v in cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for t in targets:
        print(f"| {t} | " + " | ".join(f"{means[a][v][t]:+.3f}" if t in means[a][v] else "—"
                                       for a, v in cols) + " |")
    for block, title in (("primary", "PRIMARY: CPIC zero-shot − baseline zero-shot"),
                         ("secondary_refined", "Secondary: CPIC refined − baseline refined"),
                         ("exploratory", "Exploratory (not pre-registered)")):
        rows = summary["comparisons"][block]
        if not rows:
            continue
        print(f"\n### {title}")
        print("| comparison | sessions | Δ>0 | frac | mean Δ | median Δ | sign p | Wilcoxon p | verdict |")
        print("|---|---|---|---|---|---|---|---|---|")
        for name, c in rows.items():
            verdict = {True: "SUPPORTED", False: "not supported", None: "n/a"}[c["verdict"]]
            print(f"| {name} | {c['n_sessions']} | {c['n_positive']} | {c['fraction_positive']:.2f} | "
                  f"{c['mean_gap']:+.4f} | {c['median_gap']:+.4f} | {_fmt_p(c['sign_test_p'])} | "
                  f"{_fmt_p(c['wilcoxon_p'])} | {verdict} |")
    if summary["incomplete_sessions"]:
        print(f"\nSessions with fewer than {len(SEEDS)} seeds: {summary['incomplete_sessions']}")
    print(f"\nReference-baseline reading: {summary['reference_conclusion']}")


def summarize(out_dir):
    records = load_records(out_dir, EXPERIMENT)
    if not records:
        print(f"No {EXPERIMENT} records under {out_dir}")
        return None
    summary = {r: summarize_records(records, r) for r in (PRIMARY, SECONDARY_READOUT)}
    for s in summary.values():
        print_summary(s)
    path = Path(out_dir) / f"{EXPERIMENT}_summary.json"
    path.write_text(json.dumps(summary, indent=1, default=float))
    print(f"\nwrote {path}")
    return summary


# --------------------------------------------------------------------------------------------
# NERSC command list
# --------------------------------------------------------------------------------------------

def nersc_commands(source=DEFAULT_SOURCE, seeds=SEEDS, out="results/nov23"):
    """One command per (dev target, seed), every arm. Lockbox sessions are not in the dev list."""
    roles = session_roles()
    if roles is None:
        raise FileNotFoundError("experiments/nov23/session_roles.json is missing")
    lockbox = set(roles["indy"]["lockbox"])
    targets = [t for t in roles["indy"]["dev"] if t != source and t not in lockbox]
    return [f"uv run --extra dca --extra cebra python experiments/nov23/ws1_baselines.py "
            f"--source {source} --target {t} --seed {s} --device cuda --out {out}"
            for t in targets for s in seeds]


def main(argv=None):
    parser = argparse.ArgumentParser(description="WS1 baselines for electrode-space transfer")
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--target", default=None, help="registry session name of the target")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "nov23"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-dca-init", action="store_true",
                        help="Debug only: CPIC/CPC without DCA initialization (not the benchmark)")
    parser.add_argument("--summarize", metavar="OUT_DIR", default=None)
    parser.add_argument("--make-commands", metavar="PATH", default=None,
                        help="Write the NERSC command list (one per dev target x seed) to PATH")
    args = parser.parse_args(argv)

    if args.summarize:
        summarize(args.summarize)
        return
    if args.make_commands:
        commands = nersc_commands(args.source)
        Path(args.make_commands).write_text(
            "# WS1 baselines: every dev target x seeds 0-2, all arms. Generated by\n"
            f"# python experiments/nov23/ws1_baselines.py --make-commands {args.make_commands}\n"
            + "\n".join(commands) + "\n")
        print(f"wrote {len(commands)} commands to {args.make_commands}")
        return
    if args.target is None:
        parser.error("--target is required unless --summarize or --make-commands is given")
    if args.target == args.source:
        parser.error("target and source are the same session")

    from cpic.utils.helpers import resolve_device
    device = resolve_device(args.device)
    prep = PrepConfig()
    t0 = time.perf_counter()
    source, target = get_session(args.source, prep), get_session(args.target, prep)
    print(f"loaded {args.source}, {args.target} in {time.perf_counter() - t0:.1f}s", flush=True)
    run_target(source, target, args.arms, device, args.seed, args.out,
               use_dca=not args.no_dca_init, prep=prep.key_dict())


if __name__ == "__main__":
    main()
