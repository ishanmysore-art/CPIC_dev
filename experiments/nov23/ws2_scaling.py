"""
WS2 multi-session pretraining: does a behavior-free CPIC pretrained on K pooled Indy sessions
transfer better to UNSEEN sessions as K grows?  (PREREG.md section 2 and the Wed Nov 18 WS2
amendments. Design and rationale: experiments/nov23/ws2/DESIGN.md.)

One command = one pretrained model = one (K, subset, seed, variant). The model is trained once
on its source sessions and then evaluated on all 7 evaluation sessions in the same run.

Sessions (binding, from ws2_split.json): 7 evaluation sessions that are never sources, and for
each K in {1, 2, 4, 8, 16} three date-stratified source subsets; K = "all" is the whole
21-session source pool (one subset).

Data: every session through the registry with PrepConfig(representation="electrode",
fixed_coordinates=True): all 96 M1 electrodes, each session centered with ITS OWN train-split
means (normalization adaptation, unlabeled); electrodes silent in a session are exactly 0.
Sessions whose electrode names differ from the first source's are excluded and listed.

Training (cpic.multisession.fit_pooled, CPIC.py unchanged, WS6 factorized critic on):
    standard       benchmark recipe, 10 epochs over all pooled windows, single-session batches
    step_matched   K = "all", stopped after exactly as many optimizer steps as the K = 1 run on
                   subset --match-subset (data diversity without extra training length)
    mixed          K = "all" with minibatches mixed across sessions (the ablation)

Readouts (behavior enters ONLY here, after the model is frozen):
    frozen pooled decoder  linear decoders (window 3, offsets 5/10/15) fit on the pooled SOURCE
                           train latents: cursor velocity (PRIMARY) and cursor position
                           re-standardized with each session's own train statistics
    per evaluation session:
      zero_shot                    frozen model, target's own centering
      refine_pretrained            read-in initialized at the pooled encoder, refined on the
                                   target's unlabeled train split against the frozen pooled critic
      refine_random / refine_fresh same init and steps; matched frozen random critic / fresh critic
      refine_pretrained_shuffled   pretrained critic, trained on the target with every electrode
                                   circularly shifted (no shared dynamics); evaluated on real data
      few_shot                     linear decoder fit on the first k minutes of the target's train
                                   split (k = 0.5, 1, 2, 5, full) on frozen zero-shot latents, raw
                                   electrodes, and target-fit PCA (d = 32); scored on target test
      bound                        held-out InfoNCE of the target test split under the frozen
                                   pooled critic (mean latents; sampled latents alongside)

One record per run: <out>/ws2_scaling/<run_id>.json (cpic.results). An existing record is
skipped. The trained state_dict goes to <model-dir>/ws2_scaling/<run_id>.pt (default
$SCRATCH/cpic-ws2-models) and is reused if the run is resubmitted before its record exists.

    PYTHONPATH=src python experiments/nov23/ws2_scaling.py prepare
    PYTHONPATH=src python experiments/nov23/ws2_scaling.py run --k 4 --subset 0 --seed 0
    PYTHONPATH=src python experiments/nov23/ws2_scaling.py run --k all --subset 0 --seed 0 --variant mixed
    PYTHONPATH=src python experiments/nov23/ws2_scaling.py run --k all --subset 0 --seed 0 --variant step_matched --match-subset 2
    PYTHONPATH=src python experiments/nov23/ws2_scaling.py summarize results/nov23
    PYTHONPATH=src python experiments/nov23/ws2_scaling.py make-commands scripts/nersc
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "experiments" / "cross_session"))  # transfer_common

from cpic.evaluation import (cursor_velocity, encode, fit_linear_decoder,  # noqa: E402
                             heldout_bounds, prepare_linear_decode_data, score_linear_decoder)
from cpic.exp_utils.registry import PrepConfig, column_names, get_session  # noqa: E402
from cpic.multisession import (BENCHMARK, fit_pooled, fit_readin, pooled_epoch_batches,  # noqa: E402
                               session_window_counts, steps_per_epoch, transformed_encoder_state)
from cpic.results import load_records, make_record, result_exists, write_record  # noqa: E402
from transfer_common import DECODING_WINDOW, OFFSETS, score_decoders  # noqa: E402

EXPERIMENT = "ws2_scaling"
SPLIT_PATH = HERE / "ws2_split.json"
PREP = PrepConfig(representation="electrode", fixed_coordinates=True)
SEGMENTS = ("train", "test")
PRIMARY = "velocity"
SECONDARY = "position_restandardized"
READOUTS = (PRIMARY, SECONDARY)
SEEDS = (0, 1, 2)
VARIANTS = ("standard", "step_matched", "mixed")
# name -> (critic arm passed to fit_readin, train on the circularly shuffled target?)
REFINE_ARMS = {"refine_pretrained": ("pretrained", False), "refine_random": ("random", False),
               "refine_fresh": ("fresh", False), "refine_pretrained_shuffled": ("pretrained", True)}
FEWSHOT_MINUTES = (0.5, 1, 2, 5, "full")
FEWSHOT_REPRESENTATIONS = ("cpic_frozen", "raw_electrodes", "pca")
PCA_DIM = 32
SESSION_ID_MAX_BATCHES = 64  # batches per mode for the session-identity diagnostic

# PREREG section 2, restated for 7 evaluation sessions by the Nov 18 amendment (item 9).
DECISION_ALPHA = 0.05
DECISION_MIN_POSITIVE = 6
N_PERMUTATIONS = 20000


def load_split(path=SPLIT_PATH):
    return json.loads(Path(path).read_text())


def k_label(k):
    return "all" if str(k) == "all" else str(int(k))


def k_numeric(k, split):
    """K as a number for rank statistics: "all" = the size of the source pool (largest K)."""
    return len(split["source_pool"]) if k_label(k) == "all" else int(k)


def source_names(split, k, subset):
    subsets = split["subsets"][k_label(k)]
    if not 0 <= subset < len(subsets):
        raise ValueError(f"K={k} has subsets 0..{len(subsets) - 1}; got {subset}")
    names = list(subsets[subset])
    overlap = set(names) & set(split["evaluation"])
    if overlap:
        raise ValueError(f"evaluation sessions used as sources: {sorted(overlap)}")
    return names


def run_id(k, subset, seed, variant="standard", match_subset=None):
    rid = f"K{k_label(k)}_sub{subset}_seed{seed}"
    if variant == "step_matched":
        return f"{rid}_stepmatched_K1sub{match_subset}"
    if variant == "mixed":
        return f"{rid}_mixed"
    return rid


def default_model_dir():
    scratch = os.environ.get("SCRATCH")
    return Path(scratch) / "cpic-ws2-models" if scratch else REPO_ROOT / ".ws2_models"


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------

def load_sessions(names, prep=PREP, reference=None):
    """
    Registry sessions in fixed electrode coordinates. Returns (sessions, reference names,
    excluded) where a session is excluded (and listed) when its electrode names differ from
    ``reference`` (default: the first session's). None are expected on one Utah array.
    """
    sessions, excluded = {}, {}
    for name in names:
        session = get_session(name, prep)
        cols = column_names(session)
        if reference is None:
            reference = cols
        if cols != reference:
            excluded[name] = "electrode names differ from the source pool's"
            continue
        sessions[name] = session
    return sessions, reference, excluded


def neural(session):
    """The only thing training and adaptation ever see: preprocessed electrode arrays."""
    return {s: np.asarray(session["X"][s], dtype=np.float32) for s in SEGMENTS}


def behavior_targets(position, bin_width_s, stats_from=None):
    """
    Velocity and position re-standardized with ``stats_from``'s statistics (default: the
    train split of ``position``, i.e. the session's own train statistics).
    """
    pos = {s: np.asarray(p, dtype=np.float64) for s, p in position.items()}
    ref = pos["train"] if stats_from is None else np.asarray(stats_from, dtype=np.float64)
    mu, sd = ref.mean(axis=0), ref.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return {PRIMARY: {s: cursor_velocity(p, bin_width_s) for s, p in pos.items()},
            SECONDARY: {s: (p - mu) / sd for s, p in pos.items()}}


def session_targets(session):
    position = {s: session["Y"][s]["cursor_pos"] for s in SEGMENTS}
    return behavior_targets(position, session["cfg"]["bin_width_s"])


# --------------------------------------------------------------------------------------------
# Decoders and few-shot readouts (behavior only here)
# --------------------------------------------------------------------------------------------

def fit_pooled_decoders(Z_list, targets_list):
    """
    One linear decoder per (readout, offset), fit on all source sessions' TRAIN latents at once.
    The lag/offset design is built per session and then stacked, so no decoding window or
    offset pairs a latent from one session with behavior from another.
    """
    from sklearn.linear_model import LinearRegression
    decoders = {}
    for name in READOUTS:
        decoders[name] = {}
        for o in OFFSETS:
            parts = [prepare_linear_decode_data(Z, t[name], DECODING_WINDOW, o)
                     for Z, t in zip(Z_list, targets_list)]
            design = np.concatenate([p[0] for p in parts])
            target = np.concatenate([p[1] for p in parts])
            decoders[name][o] = LinearRegression().fit(design, target)
    return decoders


def fit_pca(X_train, d=PCA_DIM):
    from sklearn.decomposition import PCA
    pca = PCA(n_components=min(d, X_train.shape[1]), svd_solver="full").fit(X_train)
    return lambda X: (np.asarray(X, np.float64) - pca.mean_) @ pca.components_.T


def few_shot(representations, position, bin_width_s, minutes=FEWSHOT_MINUTES):
    """
    Decoders fit on the first k minutes of the target's TRAIN split (labels from the START of
    the split), scored on the whole test split. Standardization of position uses the labeled
    window's statistics only, so no label from beyond the k minutes is used.

    representations : {name: {"train": array, "test": array}} (frozen latents, electrodes, PCA)
    """
    n_train = len(position["train"])
    out = {}
    for k in minutes:
        key = "full" if k == "full" else f"{float(k):g}min"
        n_lab = n_train if k == "full" else int(round(float(k) * 60.0 / bin_width_s))
        if n_lab > n_train:
            out[key] = {"n_labeled_bins": n_lab, "available": False}
            continue
        lab = {"train": position["train"][:n_lab], "test": position["test"]}
        targets = behavior_targets(lab, bin_width_s, stats_from=lab["train"])
        entry = {"n_labeled_bins": n_lab, "available": True}
        for rep, Z in representations.items():
            entry[rep] = {}
            for name in READOUTS:
                scores = {str(o): score_linear_decoder(
                    fit_linear_decoder(Z["train"][:n_lab], targets[name]["train"], DECODING_WINDOW, o),
                    Z["test"], targets[name]["test"], DECODING_WINDOW, o) for o in OFFSETS}
                entry[rep][name] = {"r2_by_offset": scores, "r2_mean": float(np.mean(list(scores.values())))}
        out[key] = entry
    return out


# --------------------------------------------------------------------------------------------
# Neural-only diagnostics
# --------------------------------------------------------------------------------------------

def critic_bound(model, critic, X, batch_size, seed):
    from cpic.identifiability import critic_bound_under_transform
    return critic_bound_under_transform(model, X, critic=critic, batch_size=batch_size, seed=seed)


def session_identity_bounds(model, X_list, batch_size, seed, max_batches=SESSION_ID_MAX_BATCHES):
    """
    Frozen-critic InfoNCE on held-out source windows (mean latents), batched two ways: one
    session per batch vs sessions mixed. A critic that recognizes sessions scores much higher
    on mixed batches, where other-session negatives are easy to reject. Neural-only.
    """
    import torch
    from cpic.mi import infonce_lower_bound
    T, device = model.T, model.device
    n_windows = session_window_counts(X_list, T)
    Z_all = torch.as_tensor(np.concatenate([encode(model, X) for X in X_list]),
                            dtype=torch.float32, device=device)
    row_offset = np.concatenate([[0], np.cumsum([len(X) for X in X_list])[:-1]]).astype(np.int64)
    offsets = torch.arange(2 * T, device=device)
    out = {}
    was_training = model.critic.training
    model.critic.eval()
    try:
        with torch.no_grad():
            for mode, mixed in (("single_session", False), ("mixed", True)):
                if not mixed and min(n_windows) < batch_size:
                    out[mode] = None
                    continue
                if mixed and len(X_list) == 1:
                    out[mode] = None  # nothing to mix
                    continue
                batches = pooled_epoch_batches(n_windows, batch_size, np.random.default_rng(seed),
                                               mixed_batches=mixed)[:max_batches]
                values = []
                for batch in batches:
                    starts = torch.as_tensor(row_offset[batch[:, 0]] + batch[:, 1], device=device)
                    w = Z_all[starts[:, None] + offsets]
                    values.append(float(infonce_lower_bound(model.critic(
                        w[:, :T].reshape(len(batch), -1), w[:, T:].reshape(len(batch), -1)))))
                out[mode] = float(np.mean(values))
    finally:
        model.critic.train(was_training)
    if out.get("single_session") is not None and out.get("mixed") is not None:
        out["mixed_minus_single"] = out["mixed"] - out["single_session"]
    return out


# --------------------------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------------------------

def train_or_load(X_list, device, seed, cfg, use_dca, variant, max_steps, model_path, meta):
    """Train the pooled model, or reload it if a previous attempt of this run saved it."""
    import torch
    from cpic.multisession import make_cpic
    if model_path.exists():
        saved = torch.load(model_path, map_location=device, weights_only=False)
        if saved["meta"] != meta:
            raise ValueError(f"{model_path} was saved for a different configuration")
        model = make_cpic(saved["xdim"], device, cfg)
        model.load_state_dict(saved["state_dict"])
        print(f"reloaded pooled model {model_path}", flush=True)
        return model, saved["info"], {"train_s": 0.0, "reloaded": True}
    t0 = time.perf_counter()
    model, info = fit_pooled(X_list, device, seed, cfg, use_dca=use_dca, max_steps=max_steps,
                             mixed_batches=(variant == "mixed"))
    train_s = time.perf_counter() - t0
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = model_path.with_name(model_path.name + f".{os.getpid()}.tmp")
    torch.save({"state_dict": model.state_dict(), "xdim": int(X_list[0].shape[1]), "cfg": cfg,
                "info": info, "meta": meta}, tmp)
    os.replace(tmp, model_path)
    return model, info, {"train_s": train_s, "reloaded": False}


def evaluate_target(pooled, decoders, target, cfg, seed, device, eval_index, refine=True,
                    fewshot_minutes=FEWSHOT_MINUTES):
    from transfer_sessions import circular_shuffle, relative_change
    X = neural(target)
    Y = session_targets(target)
    test_targets = {name: Y[name]["test"] for name in READOUTS}
    bin_width_s = target["cfg"]["bin_width_s"]
    timings = {}

    def readout(model):
        Z_test = encode(model, X["test"])
        return {"frozen_pooled_decoder": score_decoders(decoders, Z_test, test_targets),
                "bound_pooled_critic_test": critic_bound(model, pooled.critic, X["test"],
                                                         cfg["batch_size"], seed)}

    t0 = time.perf_counter()
    out = {"zero_shot": readout(pooled)}
    out["zero_shot"]["bound_pooled_critic_test_sampled"] = heldout_bounds(
        pooled, X["test"], cfg["batch_size"], seed=seed)["I_predictive_mean"]
    timings["zero_shot_s"] = time.perf_counter() - t0

    if refine:
        init_state = transformed_encoder_state(pooled.encoder)
        shuffled_train = circular_shuffle(X["train"], np.random.default_rng([seed, eval_index]))
        for name, (critic_arm, shuffled) in REFINE_ARMS.items():
            t0 = time.perf_counter()
            model, history = fit_readin(shuffled_train if shuffled else X["train"], device, seed,
                                        critic_arm, source_critic=pooled.critic, cfg=cfg,
                                        init_encoder_state=init_state)
            out[name] = {**readout(model), "relative_change_from_init": relative_change(model, init_state),
                         "final_train_I_predictive": history[-1]["I_predictive"]}
            timings[f"{name}_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    pca = fit_pca(X["train"])
    reps = {"cpic_frozen": {s: encode(pooled, X[s]) for s in SEGMENTS},
            "raw_electrodes": X,
            "pca": {s: pca(X[s]) for s in SEGMENTS}}
    position = {s: target["Y"][s]["cursor_pos"] for s in SEGMENTS}
    out["few_shot"] = few_shot(reps, position, bin_width_s, fewshot_minutes)
    timings["few_shot_s"] = time.perf_counter() - t0
    out["n_silent_electrodes_train"] = int((np.asarray(target["train_rate_hz"]) == 0).sum())
    return out, timings


def run_one(k, subset, seed, variant="standard", match_subset=None, *, out_dir, model_dir=None,
            device="cpu", cfg=BENCHMARK, use_dca=True, refine=True, fewshot_minutes=FEWSHOT_MINUTES,
            split=None, prep=PREP):
    """
    Train one pooled model and evaluate it on every evaluation session; write one record.
    Returns the record path, or None if the record already exists.
    """
    from cpic.models import use_factorized_critic
    split = load_split() if split is None else split
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}; got {variant!r}")
    if variant != "standard" and k_label(k) != "all":
        raise ValueError(f"the {variant} variant is defined for K='all' only")
    if (variant == "step_matched") != (match_subset is not None):
        raise ValueError("--match-subset is required for, and only for, the step_matched variant")
    rid = run_id(k, subset, seed, variant, match_subset)
    if result_exists(out_dir, EXPERIMENT, rid):
        print(f"[skip] {rid}: record exists", flush=True)
        return None
    use_factorized_critic(True)  # every WS2 arm (Nov 18 amendment, item 3)
    model_dir = Path(model_dir) if model_dir is not None else default_model_dir()
    timings = {}

    t0 = time.perf_counter()
    names = source_names(split, k, subset)
    sources, reference, excluded = load_sessions(names, prep)
    targets, _, excluded_eval = load_sessions(split["evaluation"], prep, reference=reference)
    excluded.update(excluded_eval)
    timings["load_s"] = time.perf_counter() - t0
    if not sources:
        raise RuntimeError("no usable source sessions")

    max_steps = None
    if variant == "step_matched":
        # Same number of optimizer steps as the K = 1 run on that subset (deterministic from
        # the K = 1 session's train length; nothing from that run's results is used).
        k1_name = source_names(split, 1, match_subset)[0]
        k1, _, _ = load_sessions([k1_name], prep, reference=reference)
        if not k1:
            raise RuntimeError(f"K=1 session {k1_name} was excluded")
        n1 = session_window_counts([neural(k1[k1_name])["train"]], cfg["T"])
        max_steps = cfg["epochs"] * steps_per_epoch(n1, cfg["batch_size"])

    X_src = {n: neural(s) for n, s in sources.items()}
    meta = {"run_id": rid, "sources": list(sources), "seed": int(seed), "variant": variant,
            "max_steps": max_steps, "use_dca": bool(use_dca), "cfg": dict(cfg)}
    pooled, info, train_timing = train_or_load(
        [X_src[n]["train"] for n in sources], device, seed, cfg, use_dca, variant, max_steps,
        model_dir / EXPERIMENT / f"{rid}.pt", meta)
    timings.update(train_timing)
    print(f"{rid}: {len(sources)} sources, {info['total_steps']} steps "
          f"({info['steps_per_epoch']}/epoch), final train I_pred {info['final_train_I_predictive']:.3f}",
          flush=True)

    # Frozen decoders on pooled SOURCE train latents (behavior enters here, after freezing).
    t0 = time.perf_counter()
    Z_src = {n: {s: encode(pooled, X_src[n][s]) for s in SEGMENTS} for n in sources}
    Y_src = {n: session_targets(sources[n]) for n in sources}
    decoders = fit_pooled_decoders([Z_src[n]["train"] for n in sources],
                                   [{r: Y_src[n][r]["train"] for r in READOUTS} for n in sources])
    source_metrics = {n: {
        "frozen_pooled_decoder_test": score_decoders(
            decoders, Z_src[n]["test"], {r: Y_src[n][r]["test"] for r in READOUTS}),
        "bound_pooled_critic_test": critic_bound(pooled, pooled.critic, X_src[n]["test"],
                                                 cfg["batch_size"], seed)} for n in sources}
    session_id = session_identity_bounds(pooled, [X_src[n]["test"] for n in sources],
                                         cfg["batch_size"], seed)
    timings["source_readouts_s"] = time.perf_counter() - t0

    target_metrics = {}
    for i, name in enumerate(split["evaluation"]):
        if name not in targets:
            continue
        target_metrics[name], t = evaluate_target(pooled, decoders, targets[name], cfg, seed, device,
                                                  i, refine=refine, fewshot_minutes=fewshot_minutes)
        timings.update({f"{name}/{key}": v for key, v in t.items()})
        zs = target_metrics[name]["zero_shot"]["frozen_pooled_decoder"][PRIMARY]["r2_mean"]
        print(f"  {name}: zero-shot velocity R² {zs:+.3f}", flush=True)

    config = {"k": k_label(k), "k_numeric": k_numeric(k, split), "subset": int(subset),
              "seed": int(seed), "variant": variant, "match_subset": match_subset,
              "max_steps": max_steps, "model_cfg": dict(cfg), "use_dca_init": bool(use_dca),
              "factorized_critic": True, "single_session_batches": variant != "mixed",
              "refine_arms": list(REFINE_ARMS) if refine else [],
              "fewshot_minutes": [str(m) for m in fewshot_minutes], "pca_dim": PCA_DIM,
              "prep": prep.key_dict(), "split_seed": split.get("seed"),
              "model_path": str(model_dir / EXPERIMENT / f"{rid}.pt")}
    metrics = {"training": {k_: v for k_, v in info.items() if k_ != "history"},
               "session_identity_bounds": session_id, "sources": source_metrics,
               "targets": target_metrics, "primary_readout": PRIMARY,
               "excluded_sessions": excluded}
    record = make_record(EXPERIMENT, rid, config, metrics,
                         sessions={"source": list(sources), "target": list(target_metrics)},
                         splits={n: s["splits"] for n, s in {**sources, **targets}.items()},
                         timings=timings, extra={"train_history": info["history"]})
    path = write_record(record, out_dir)
    print(f"{rid} -> {path}", flush=True)
    return path


def prepare(split=None, prep=PREP):
    """Fill the registry cache for every WS2 session (run once, e.g. on a login node)."""
    split = load_split() if split is None else split
    names = list(split["evaluation"]) + list(split["source_pool"])
    _, _, excluded = load_sessions(names, prep)
    print(f"cached {len(names)} sessions; excluded: {excluded or 'none'}")


# --------------------------------------------------------------------------------------------
# Summary: PREREG section 2 decision rule
# --------------------------------------------------------------------------------------------

def zero_shot_r2(t, readout=PRIMARY):
    return t["zero_shot"]["frozen_pooled_decoder"][readout]["r2_mean"]


def refined_r2(t, readout=PRIMARY):
    return t["refine_pretrained"]["frozen_pooled_decoder"][readout]["r2_mean"]


def cell_means(records, getter, variant="standard"):
    """
    {K label: {evaluation session: value}}: seeds averaged first within each subset, then
    subsets averaged (Nov 18 amendment, item 8). Records missing the quantity are skipped.
    """
    raw = {}
    for r in records:
        c = r["config"]
        if c["variant"] != variant:
            continue
        key = c["k"] if variant != "step_matched" else "all"
        sub = c["subset"] if variant != "step_matched" else c["match_subset"]
        for session, t in r["metrics"]["targets"].items():
            try:
                value = getter(t)
            except (KeyError, TypeError):
                continue
            if value is None or not np.isfinite(value):
                continue
            raw.setdefault(key, {}).setdefault(session, {}).setdefault(sub, []).append(value)
    return {k: {s: float(np.mean([np.mean(v) for v in by_sub.values()])) for s, by_sub in by_s.items()}
            for k, by_s in raw.items()}


def blocked_spearman(table, k_order, k_values, n_perm=N_PERMUTATIONS, seed=0):
    """
    Spearman rho between K and the outcome, with evaluation sessions as blocks.

    Statistic (primary): the mean over sessions of the within-session Spearman rho between K
    and the outcome (each session contributes its own ranking of the K values). Null: the K
    labels are permuted independently within every session; two-sided p from |rho|.
    Also returned: the pooled rho over all (K, session) cells, under the same blocked null.
    Only sessions with a value at every K enter.
    """
    from scipy.stats import rankdata
    sessions = sorted(s for s in set().union(*[table.get(k, {}).keys() for k in k_order])
                      if all(s in table.get(k, {}) for k in k_order))
    if len(sessions) < 2 or len(k_order) < 3:
        return {"n_sessions": len(sessions), "rho": float("nan"), "p": float("nan"),
                "pooled_rho": float("nan"), "pooled_p": float("nan")}
    Y = np.array([[table[k][s] for k in k_order] for s in sessions])          # (n_sess, n_K)
    rx = rankdata(np.asarray(k_values, dtype=float))
    rxc = rx - rx.mean()
    ry = np.vstack([rankdata(row) for row in Y])
    ryc = ry - ry.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(ryc, axis=1) * np.linalg.norm(rxc)
    ok = norms > 0                                   # a constant row has no ranking: rho = 0

    def within(ryc_perm):                            # (..., n_sess, n_K) -> (...)
        r = np.where(ok, (ryc_perm @ rxc) / np.where(ok, norms, 1.0), 0.0)
        return r.mean(axis=-1)

    def pooled(Yp):                                  # (..., n_sess, n_K) -> (...)
        flat_y = Yp.reshape(*Yp.shape[:-2], -1)
        flat_x = np.broadcast_to(np.asarray(k_values, float), Y.shape).reshape(-1)
        rxp = rankdata(flat_x)
        ryp = rankdata(flat_y, axis=-1)
        a, b = rxp - rxp.mean(), ryp - ryp.mean(axis=-1, keepdims=True)
        return (b @ a) / (np.linalg.norm(a) * np.linalg.norm(b, axis=-1))

    rng = np.random.default_rng(seed)
    perms = np.argsort(rng.random((n_perm, len(sessions), len(k_order))), axis=-1)
    null_within = within(np.take_along_axis(np.broadcast_to(ryc, perms.shape), perms, axis=-1))
    null_pooled = pooled(np.take_along_axis(np.broadcast_to(Y, perms.shape), perms, axis=-1))
    rho, prho = float(within(ryc)), float(pooled(Y))
    p = (1 + np.sum(np.abs(null_within) >= abs(rho) - 1e-12)) / (n_perm + 1)
    pp = (1 + np.sum(np.abs(null_pooled) >= abs(prho) - 1e-12)) / (n_perm + 1)
    per_session = {s: float(np.where(ok[i], ryc[i] @ rxc / (norms[i] if ok[i] else 1.0), 0.0))
                   for i, s in enumerate(sessions)}
    return {"n_sessions": len(sessions), "rho": rho, "p": float(p), "pooled_rho": prho,
            "pooled_p": float(pp), "per_session_rho": per_session, "n_permutations": n_perm}


def k_order_of(table, split):
    order = [k_label(k) for k in split["k_values"]]
    return [k for k in order if k in table]


def decision(table, split, n_perm=N_PERMUTATIONS):
    """
    PREREG section 2 as amended: supported iff rho > 0, permutation p < 0.05, and
    K=all - K=1 > 0 in at least 6 of the 7 evaluation sessions. Verdict None until every
    (K, evaluation session) cell has data.
    """
    order = k_order_of(table, split)
    test = blocked_spearman(table, order, [k_numeric(k, split) for k in order], n_perm=n_perm)
    gaps = {s: table["all"][s] - table["1"][s]
            for s in sorted(set(table.get("all", {})) & set(table.get("1", {})))}
    n_pos = int(sum(g > 0 for g in gaps.values()))
    complete = (order == [k_label(k) for k in split["k_values"]]
                and all(set(split["evaluation"]) <= set(table[k]) for k in order))
    verdict = None
    if complete:
        verdict = bool(test["rho"] > 0 and test["p"] < DECISION_ALPHA and n_pos >= DECISION_MIN_POSITIVE)
    return {"spearman": test, "all_minus_1": gaps, "n_positive": n_pos, "n_sessions_gap": len(gaps),
            "min_positive_required": DECISION_MIN_POSITIVE, "complete": complete, "verdict": verdict}


def fewshot_table(records, readout=PRIMARY):
    """{K: {minutes: {representation: mean over evaluation sessions}}} (standard runs)."""
    out = {}
    for rep in FEWSHOT_REPRESENTATIONS:
        for minutes in FEWSHOT_MINUTES:
            key = "full" if minutes == "full" else f"{float(minutes):g}min"

            def get(t, key=key, rep=rep):
                entry = t["few_shot"][key]
                return entry[rep][readout]["r2_mean"] if entry.get("available") else None
            for k, by_s in cell_means(records, get).items():
                out.setdefault(k, {}).setdefault(key, {})[rep] = float(np.mean(list(by_s.values())))
    return out


def summarize_records(records, split, n_perm=N_PERMUTATIONS):
    standard = cell_means(records, zero_shot_r2)
    summary = {"primary": decision(standard, split, n_perm), "curves": {}, "ablations": {}}
    curves = {
        "zero_shot_velocity": standard,
        "zero_shot_position_restandardized": cell_means(records, lambda t: zero_shot_r2(t, SECONDARY)),
        "refined_velocity": cell_means(records, refined_r2),
        "refinement_gain_velocity": cell_means(records, lambda t: refined_r2(t) - zero_shot_r2(t)),
        "refine_random_velocity": cell_means(
            records, lambda t: t["refine_random"]["frozen_pooled_decoder"][PRIMARY]["r2_mean"]),
        "refine_fresh_velocity": cell_means(
            records, lambda t: t["refine_fresh"]["frozen_pooled_decoder"][PRIMARY]["r2_mean"]),
        "refine_shuffled_velocity": cell_means(
            records, lambda t: t["refine_pretrained_shuffled"]["frozen_pooled_decoder"][PRIMARY]["r2_mean"]),
        "bound_pooled_critic_test": cell_means(records, lambda t: t["zero_shot"]["bound_pooled_critic_test"]),
    }
    for name, table in curves.items():
        order = k_order_of(table, split)
        summary["curves"][name] = {
            "by_k": {k: table[k] for k in order},
            "mean_over_sessions": {k: float(np.mean(list(table[k].values()))) for k in order},
            "spearman": blocked_spearman(table, order, [k_numeric(k, split) for k in order], n_perm=n_perm),
        }
    summary["few_shot_velocity"] = fewshot_table(records)

    # Ablations at K = "all".
    def per_session(variant, getter=zero_shot_r2):
        return cell_means(records, getter, variant).get("all", {})
    k1, k_all = standard.get("1", {}), standard.get("all", {})
    step = per_session("step_matched")
    mixed = per_session("mixed")
    if step:
        summary["ablations"]["step_matched"] = {
            "zero_shot_velocity": step,
            "minus_K1": {s: step[s] - k1[s] for s in sorted(set(step) & set(k1))},
            "K_all_minus_step_matched": {s: k_all[s] - step[s] for s in sorted(set(step) & set(k_all))},
        }
    if mixed:

        def training(variant):
            values = [r["metrics"]["training"]["final_train_I_predictive"] for r in records
                      if r["config"]["variant"] == variant and r["config"]["k"] == "all"]
            return float(np.mean(values)) if values else None

        def session_gap(variant):
            values = [r["metrics"]["session_identity_bounds"].get("mixed_minus_single") for r in records
                      if r["config"]["variant"] == variant and r["config"]["k"] == "all"]
            values = [v for v in values if v is not None]
            return float(np.mean(values)) if values else None
        summary["ablations"]["mixed"] = {
            "zero_shot_velocity": mixed,
            "mixed_minus_standard": {s: mixed[s] - k_all[s] for s in sorted(set(mixed) & set(k_all))},
            "final_train_I_predictive": {"mixed": training("mixed"), "standard": training("standard")},
            "heldout_mixed_minus_single_session_bound": {"mixed": session_gap("mixed"),
                                                         "standard": session_gap("standard")},
            "bound_pooled_critic_test": {
                "mixed": per_session("mixed", lambda t: t["zero_shot"]["bound_pooled_critic_test"]),
                "standard": curves["bound_pooled_critic_test"].get("all", {})},
        }
    return summary


def fmt(x):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def print_curve(name, curve, sessions):
    order = list(curve["by_k"])
    print(f"\n### {name}\n| session | " + " | ".join(f"K={k}" for k in order) + " |")
    print("|---|" + "---|" * len(order))
    for s in sessions:
        print(f"| {s} | " + " | ".join(fmt(curve["by_k"][k].get(s)) for k in order) + " |")
    print("| **mean** | " + " | ".join(fmt(curve["mean_over_sessions"][k]) for k in order) + " |")
    t = curve["spearman"]
    print(f"Spearman (mean within-session) rho {fmt(t['rho'])}, blocked permutation p "
          f"{t['p']:.4f}; pooled rho {fmt(t['pooled_rho'])} (p {t['pooled_p']:.4f}); "
          f"n={t['n_sessions']} sessions")


def summarize(results_dir, split=None):
    split = load_split() if split is None else split
    records = load_records(results_dir, EXPERIMENT)
    if not records:
        print(f"No {EXPERIMENT} records in {results_dir}")
        return None
    summary = summarize_records(records, split)
    sessions = split["evaluation"]
    counts = {}
    for r in records:
        c = r["config"]
        counts.setdefault((c["variant"], c["k"]), 0)
        counts[(c["variant"], c["k"])] += 1
    print("## WS2 records: " + ", ".join(f"{v} K={k}: {n}" for (v, k), n in sorted(counts.items())))
    p = summary["primary"]
    print("\n## Primary (PREREG section 2): zero-shot frozen-decoder velocity R² vs K")
    print_curve("zero-shot velocity R²", summary["curves"]["zero_shot_velocity"], sessions)
    print(f"K=all − K=1 positive in {p['n_positive']}/{p['n_sessions_gap']} sessions "
          f"(need ≥ {p['min_positive_required']} of 7): "
          + ", ".join(f"{s[5:]} {fmt(g)}" for s, g in p["all_minus_1"].items()))
    verdict = {None: "INCOMPLETE (not every K x evaluation-session cell has data)",
               True: "SUPPORTED", False: "NOT SUPPORTED"}[p["verdict"]]
    print(f"**Decision: {verdict}**  (rho > 0, p < {DECISION_ALPHA}, and ≥ {DECISION_MIN_POSITIVE}/7 positive)")

    print("\n## Secondary curves")
    for name in ("refined_velocity", "refinement_gain_velocity", "refine_random_velocity",
                 "refine_fresh_velocity", "refine_shuffled_velocity", "bound_pooled_critic_test",
                 "zero_shot_position_restandardized"):
        print_curve(name, summary["curves"][name], sessions)
    print("\n### Few-shot velocity R² (mean over evaluation sessions)")
    for k, by_min in summary["few_shot_velocity"].items():
        print(f"K={k}: " + "; ".join(f"{m}: " + ", ".join(f"{rep} {fmt(v)}" for rep, v in reps.items())
                                     for m, reps in by_min.items()))

    print("\n## Ablations at K=all")
    if "step_matched" in summary["ablations"]:
        a = summary["ablations"]["step_matched"]
        print("step-matched − K=1: " + ", ".join(f"{s[5:]} {fmt(g)}" for s, g in a["minus_K1"].items()))
        print("K=all − step-matched: " + ", ".join(f"{s[5:]} {fmt(g)}" for s, g in a["K_all_minus_step_matched"].items()))
    if "mixed" in summary["ablations"]:
        a = summary["ablations"]["mixed"]
        print("mixed − standard zero-shot: " + ", ".join(f"{s[5:]} {fmt(g)}" for s, g in a["mixed_minus_standard"].items()))
        print(f"final training bound: mixed {fmt(a['final_train_I_predictive']['mixed'])}, "
              f"standard {fmt(a['final_train_I_predictive']['standard'])}")
        print(f"held-out source bound, mixed − single-session batches: mixed-trained "
              f"{fmt(a['heldout_mixed_minus_single_session_bound']['mixed'])}, standard "
              f"{fmt(a['heldout_mixed_minus_single_session_bound']['standard'])}")
    out = Path(results_dir) / "ws2_scaling_summary.json"  # not inside ws2_scaling/, where records live
    out.write_text(json.dumps(summary, indent=1, default=float))
    print(f"\nwrote {out}")
    return summary


# --------------------------------------------------------------------------------------------
# NERSC commands
# --------------------------------------------------------------------------------------------

UV = "uv run --extra dca python experiments/nov23/ws2_scaling.py run"
TIERS = {  # file stem -> K values; ordered small K first so early results arrive soon
    "ws2_scaling_small": ["1", "2", "4"],
    "ws2_scaling_mid": ["8", "16"],
    "ws2_scaling_large": ["all"],
}


def nersc_commands(split, out="results/nov23"):
    tiers = {}
    tail = f"--device cuda --out {out}"
    for stem, ks in TIERS.items():
        lines = []
        for k in ks:
            for subset in range(len(split["subsets"][k])):
                for seed in SEEDS:
                    lines.append(f"{UV} --k {k} --subset {subset} --seed {seed} {tail}")
        if "all" in ks:
            for seed in SEEDS:
                lines.append(f"{UV} --k all --subset 0 --seed {seed} --variant mixed {tail}")
            for match in range(len(split["subsets"]["1"])):
                for seed in SEEDS:
                    lines.append(f"{UV} --k all --subset 0 --seed {seed} --variant step_matched "
                                 f"--match-subset {match} {tail}")
        tiers[stem] = lines
    return tiers


def write_commands(directory, split=None):
    split = load_split() if split is None else split
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for stem, lines in nersc_commands(split).items():
        path = directory / f"{stem}_commands.txt"
        path.write_text(f"# WS2 scaling ({stem}): one pooled model per line, evaluated on all 7 "
                        f"evaluation sessions.\n# Generated by: python experiments/nov23/ws2_scaling.py "
                        f"make-commands {directory}\n" + "\n".join(lines) + "\n")
        paths.append(path)
        print(f"wrote {len(lines)} commands to {path}")
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="train one pooled model and evaluate it")
    r.add_argument("--k", required=True, help="1, 2, 4, 8, 16 or all")
    r.add_argument("--subset", type=int, default=0)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--variant", choices=VARIANTS, default="standard")
    r.add_argument("--match-subset", type=int, default=None,
                   help="step_matched only: the K=1 subset whose step count is matched")
    r.add_argument("--out", default=str(REPO_ROOT / "results" / "nov23"))
    r.add_argument("--model-dir", default=None, help="default $SCRATCH/cpic-ws2-models")
    r.add_argument("--device", default="auto")
    r.add_argument("--no-dca-init", action="store_true", help="debug only: skip DCA initialization")
    r.add_argument("--no-refine", action="store_true", help="debug only: skip the refinement arms")
    sub.add_parser("prepare", help="fill the registry cache for every WS2 session")
    s = sub.add_parser("summarize", help="PREREG section 2 decision rule and secondary curves")
    s.add_argument("results_dir")
    m = sub.add_parser("make-commands", help="write the NERSC command files")
    m.add_argument("directory")
    args = parser.parse_args(argv)

    if args.command == "prepare":
        prepare()
    elif args.command == "summarize":
        summarize(args.results_dir)
    elif args.command == "make-commands":
        write_commands(args.directory)
    else:
        from cpic.utils.helpers import resolve_device
        k = k_label(args.k)
        run_one(k, args.subset, args.seed, args.variant, args.match_subset, out_dir=args.out,
                model_dir=args.model_dir, device=resolve_device(args.device),
                use_dca=not args.no_dca_init, refine=not args.no_refine)


if __name__ == "__main__":
    main()
