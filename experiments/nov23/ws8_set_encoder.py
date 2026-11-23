"""
WS8: a population-invariant set encoder for populations without electrode correspondence.
(PREREG.md, "Amendment, Mon Nov 23, 2026: WS8". Rationale: experiments/nov23/ws8/DESIGN.md.)

Arms (src/cpic/set_encoder.py; CPIC.py unchanged, WS6 factorized critic on everywhere):
    set      per-neuron tokens [x_it, c_i] -> shared MLP -> mean + 4-query PMA pooling -> z
    stats    fixed symmetric population statistics (9 per bin) -> MLP -> z   (the baseline)
    linear   the benchmark linear CPIC fit on each session's own train split (upper reference)
    adapter  for unseen sessions: a linear read-in started from the WS3 critic selection and
             trained on the target's unlabeled train split against the frozen ``set`` critic

Sessions (sorted units, PrepConfig(representation="unit", fixed_coordinates=False)):
    training pool  the 21 ws2_split.json source_pool sessions
    within  (1)    the same 21 sessions, test splits         -> gate (a)
    indy    (2)    the 7 ws2_split.json evaluation sessions  -> gate (b), binding
    loco    (3)    the 10 session_roles.json Loco sessions   -> scope (cross-animal)
    perich  (4)    the 21 ws4_sessions.json Perich C sessions -> scope (cross-lab)

Commands (behavior enters only in evaluate/linear readouts, after the model is frozen):
    prepare                                 fill the registry cache + train-split context features
    train    --arm set|stats --seed S       train one pooled model -> $SCRATCH/cpic-ws8-models
    evaluate --arm set|stats --seed S --set within|indy|loco|perich
    linear   --session NAME --seed S        per-session linear CPIC reference
    cost                                    gate (c): per-step time of set/stats vs linear CPIC
    summarize RESULTS_DIR                   gates (a), (b), (c) and secondary endpoints
    make-commands DIR                       NERSC command files (then scripts/nersc/pack_runs.py)

Records (cpic.results, never overwritten): <out>/ws8_training/, ws8_set_encoder/, ws8_linear/,
ws8_cost/; summary -> <out>/ws8_summary.json.

    PYTHONPATH=src python experiments/nov23/ws8_set_encoder.py prepare
    PYTHONPATH=src python experiments/nov23/ws8_set_encoder.py train --arm set --seed 0 --device cuda
    PYTHONPATH=src python experiments/nov23/ws8_set_encoder.py evaluate --arm set --seed 0 --set indy --device cuda
    PYTHONPATH=src python experiments/nov23/ws8_set_encoder.py summarize results/nov23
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "cross_session"))

from cpic.exp_utils.registry import (PrepConfig, cache_dir, cache_key, get_session,  # noqa: E402
                                     load_raw, session_roles)
from cpic.multisession import BENCHMARK  # noqa: E402
from cpic.results import load_records, make_record, result_exists, write_record  # noqa: E402

PREP = PrepConfig(representation="unit", fixed_coordinates=False)
CFG = BENCHMARK
SEEDS = (0, 1, 2)
ARMS = ("set", "stats")
SETS = ("within", "indy", "loco", "perich")
UNSEEN = ("indy", "loco", "perich")
HISTORY = 0                       # tokens hold x_{i,t} only (amendment section 11)
CONTEXT_VERSION = 1               # bump if context_features changes
SEGMENTS = ("train", "test")
ADAPTER_SEED = 20261123           # Haar draws: default_rng(ADAPTER_SEED + model seed)
ADAPTER_DRAWS = 128
ADAPTER_SCORE_BATCHES = 8
BOOT_SEED = 20261123
N_BOOT = 10_000
COST_SESSION = "indy_20160418_01"
COST_STEPS, COST_SKIP = 300, 50
COST_THRESHOLD = 3.0
EXP_TRAIN, EXP_EVAL, EXP_LINEAR, EXP_COST = "ws8_training", "ws8_set_encoder", "ws8_linear", "ws8_cost"


# --------------------------------------------------------------------------------------------
# Sessions and data
# --------------------------------------------------------------------------------------------

def session_sets():
    """{set name: [session names]} from the committed split files (names only)."""
    split = json.loads((HERE / "ws2_split.json").read_text())
    ws4 = json.loads((HERE / "ws4_sessions.json").read_text())
    roles = session_roles()
    lockbox = set(roles["indy"]["lockbox"])
    sets = {"within": list(split["source_pool"]), "indy": list(split["evaluation"]),
            "loco": list(roles["loco"]["replication"]), "perich": list(ws4["expected_included"]["perich"])}
    leaked = [n for names in sets.values() for n in names if n in lockbox]
    if leaked:
        raise RuntimeError(f"lockbox sessions in a WS8 set: {leaked}")
    return sets


def training_pool():
    return session_sets()["within"]


def context_path(name):
    return cache_dir() / "ws8_context" / f"{name}_{cache_key(name, PREP)}_c{CONTEXT_VERSION}.npz"


def session_context_cached(name, session):
    """Train-split context features (N, 7), computed once from the raw counts and cached."""
    from cpic.set_encoder import session_context
    path = context_path(name)
    if path.exists():
        with np.load(path) as z:
            context = z["context"]
    else:
        raw = load_raw(name, PREP)
        context = session_context(session, raw["counts"])
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
        np.savez(tmp, context=context)
        os.replace(tmp, path)
    if context.shape[0] != session["X"]["train"].shape[1]:
        raise ValueError(f"{name}: cached context has {context.shape[0]} rows, "
                         f"session has {session['X']['train'].shape[1]} units")
    return context


def load(name):
    session = get_session(name, PREP)
    return session, session_context_cached(name, session)


def neural(session):
    """The only thing training and adaptation ever see: preprocessed unit arrays."""
    return {s: np.asarray(session["X"][s], dtype=np.float32) for s in SEGMENTS}


def train_model(arm, seed, sessions, contexts, device, cfg=CFG, max_steps=None, verbose=True):
    """
    Pooled training from registry-style sessions. Takes ``neural(session)["train"]`` and the
    train-split context of each session; ``session["Y"]`` is never read (tested).
    """
    from cpic.models import use_factorized_critic
    from cpic.set_encoder import fit_pooled_set_model
    use_factorized_critic(True)
    names = list(sessions)
    return fit_pooled_set_model(arm, [neural(sessions[n])["train"] for n in names],
                                [contexts[n] for n in names], device, seed, cfg, history=HISTORY,
                                max_steps=max_steps, verbose=verbose)


# --------------------------------------------------------------------------------------------
# Models on disk
# --------------------------------------------------------------------------------------------

def default_model_dir():
    scratch = os.environ.get("SCRATCH")
    return Path(scratch) / "cpic-ws8-models" if scratch else REPO_ROOT / ".ws8_models"


def model_path(model_dir, arm, seed):
    return Path(model_dir) / EXP_EVAL / f"{arm}_seed{seed}.pt"


def save_model(path, model, arm, seed, info, sources, cfg=CFG):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    torch.save({"state_dict": model.state_dict(), "arm": arm, "seed": int(seed), "history": HISTORY,
                "cfg": dict(cfg), "sources": list(sources),
                "info": {k: v for k, v in info.items() if k != "history"}}, tmp)
    os.replace(tmp, path)


def load_model(path, device):
    import torch
    from cpic.set_encoder import empty_encoder, make_set_cpic
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} does not exist: run `ws8_set_encoder.py train` first "
                                f"(the evaluation sbatch depends on the training sbatch)")
    saved = torch.load(path, map_location=device, weights_only=False)
    model = make_set_cpic(empty_encoder(saved["arm"], saved["cfg"]["ydim"], saved["history"]),
                          device, saved["cfg"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, saved


# --------------------------------------------------------------------------------------------
# Readouts (behavior only here)
# --------------------------------------------------------------------------------------------

def readout_tools():
    import ws2_scaling as ws2
    from transfer_common import refit_probes, score_decoders
    return ws2, refit_probes, score_decoders


def bound_mean(model, Z_test, critic, seed, cfg=CFG):
    """Held-out mean-latent InfoNCE under ``critic`` (WS2 amendment (2), item 7)."""
    from cpic.identifiability import critic_bound_under_transform
    return critic_bound_under_transform(model, None, Z=Z_test, critic=critic,
                                        batch_size=cfg["batch_size"], seed=seed)


def latent_readouts(model, Z, targets, decoders, critic, seed, cfg=CFG):
    ws2, refit_probes, score_decoders = readout_tools()
    test_targets = {r: targets[r]["test"] for r in ws2.READOUTS}
    return {"bound_test": bound_mean(model, Z["test"], critic, seed, cfg),
            "frozen_pooled_decoder": score_decoders(decoders, Z["test"], test_targets),
            "refit_probe": refit_probes(Z, {r: targets[r] for r in ws2.READOUTS})}


def critic_anchored_adapter(model, X, Z_source_train, device, seed, cfg=CFG):
    """
    The gate (b) comparator: WS3 selection under the frozen ``set`` critic (target whitened PCA,
    source latent colour, best of 128 Haar rotations on 8 x 512 train windows), then the Nov 9
    critic-anchored read-in training (``fit_readin``, critic frozen) from that start. Neural-only.
    """
    from cpic.evaluation import encode
    from cpic.identifiability import (canonical_readin, haar_orthogonal, latent_color, pca_whiten,
                                      score_rotations, select_rotation, whitened_pca)
    from cpic.multisession import fit_readin, make_cpic, seed_everything
    d, T = cfg["ydim"], cfg["T"]
    t0 = time.perf_counter()
    pca = whitened_pca(X["train"], d)
    color = latent_color(Z_source_train)
    rng = np.random.default_rng(ADAPTER_SEED + seed)
    rotations = [haar_orthogonal(d, rng) for _ in range(ADAPTER_DRAWS)]
    scores = score_rotations(model.critic, pca_whiten(pca, X["train"]), color, rotations, T, device,
                             cfg["batch_size"], seed=seed, max_batches=ADAPTER_SCORE_BATCHES)
    best = select_rotation(scores, ADAPTER_DRAWS)
    readin = canonical_readin(pca, color, rotations[best])
    seed_everything(seed)  # the same logvar init fit_readin would draw
    init = {k: v.detach().clone() for k, v in make_cpic(X["train"].shape[1], device, cfg)
            .encoder.state_dict().items()}
    init["_mean.weight"] = torch_like(readin["W"], init["_mean.weight"])
    init["_mean.bias"] = torch_like(readin["b"], init["_mean.bias"])
    selected = {"index": best, "score": float(scores[best]),
                "score_quantiles": np.quantile(scores, [0.0, 0.5, 1.0])}
    adapted, history = fit_readin(X["train"], device, seed, "pretrained", source_critic=model.critic,
                                  cfg=cfg, init_encoder_state=init)
    Z = {s: encode(adapted, X[s]) for s in SEGMENTS}
    return adapted, Z, {"selection": selected, "final_train_I_predictive": history[-1]["I_predictive"],
                        "adapter_s": time.perf_counter() - t0}


def torch_like(array, like):
    import torch
    return torch.as_tensor(np.asarray(array), dtype=like.dtype, device=like.device)


def evaluate_session(model, arm, session, context, decoders, Z_source_train, device, seed,
                     unseen, cfg=CFG):
    from cpic.evaluation import heldout_bounds
    from cpic.set_encoder import encode_tokens, session_normalization, session_tokens
    ws2, refit_probes, _ = readout_tools()
    X = neural(session)
    targets = ws2.session_targets(session)
    timings = {}
    t0 = time.perf_counter()
    # The frozen encoder's SessionNorm uses this session's TRAIN-split statistics (unlabeled).
    with session_normalization(model, X["train"], context, HISTORY):
        Z = {s: encode_tokens(model, X[s], context, HISTORY) for s in SEGMENTS}
        sampled = heldout_bounds(model, session_tokens(X["test"], context, HISTORY).numpy(),
                                 cfg["batch_size"], seed=seed)["I_predictive_mean"]
    out = {"n_units": int(X["train"].shape[1]),
           "model": latent_readouts(model, Z, targets, decoders, model.critic, seed, cfg)}
    out["model"]["bound_test_sampled"] = sampled
    timings["model_s"] = time.perf_counter() - t0
    if unseen:
        t0 = time.perf_counter()
        pca = ws2.fit_pca(X["train"])
        reps = {"model_frozen": Z, "raw_units": X, "pca": {s: pca(X[s]) for s in SEGMENTS}}
        position = {s: session["Y"][s]["cursor_pos"] for s in SEGMENTS}
        out["few_shot"] = ws2.few_shot(reps, position, session["cfg"]["bin_width_s"])
        timings["few_shot_s"] = time.perf_counter() - t0
        if arm == "set":
            adapted, Z_a, info = critic_anchored_adapter(model, X, Z_source_train, device, seed, cfg)
            out["adapter"] = {**latent_readouts(adapted, Z_a, targets, decoders, model.critic, seed, cfg),
                              **info}
            timings["adapter_s"] = info["adapter_s"]
    return out, timings


# --------------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------------

def prepare():
    """Fill the registry cache and the context cache for every WS8 session (login node)."""
    for set_name, names in session_sets().items():
        for name in names:
            t0 = time.perf_counter()
            session, context = load(name)
            print(f"{set_name:7s} {name}: {session['X']['train'].shape[1]} units, "
                  f"context {context.shape} ({time.perf_counter() - t0:.1f} s)", flush=True)


def run_train(arm, seed, device, out_dir, model_dir=None, cfg=CFG, max_steps=None):
    rid = f"{arm}_seed{seed}"
    if result_exists(out_dir, EXP_TRAIN, rid):
        print(f"[skip] {rid}: training record exists", flush=True)
        return None
    model_dir = default_model_dir() if model_dir is None else Path(model_dir)
    t0 = time.perf_counter()
    names = training_pool()
    loaded = {n: load(n) for n in names}
    load_s = time.perf_counter() - t0
    model, info = train_model(arm, seed, {n: s for n, (s, _) in loaded.items()},
                              {n: c for n, (_, c) in loaded.items()}, device, cfg, max_steps)
    path = model_path(model_dir, arm, seed)
    save_model(path, model, arm, seed, info, names, cfg)
    config = {"arm": arm, "seed": int(seed), "history_lags": HISTORY, "model_cfg": dict(cfg),
              "prep": PREP.key_dict(), "factorized_critic": True, "single_session_batches": True,
              "model_path": str(path), "max_steps": max_steps}
    record = make_record(EXP_TRAIN, rid, config, {"training": {k: v for k, v in info.items()
                                                               if k != "history"}},
                         sessions={"source": names},
                         splits={n: s["splits"] for n, (s, _) in loaded.items()},
                         timings={"load_s": load_s, "train_s": info["train_s"],
                                  "s_per_step": info["train_s"] / max(info["total_steps"], 1)},
                         extra={"train_history": info["history"]})
    out = write_record(record, out_dir)
    print(f"{rid}: {info['total_steps']} steps in {info['train_s']:.0f} s -> {path}; {out}", flush=True)
    return out


def run_evaluate(arm, seed, set_name, device, out_dir, model_dir=None, cfg=CFG):
    from cpic.models import use_factorized_critic
    from cpic.set_encoder import encode_tokens, session_normalization
    use_factorized_critic(True)
    rid = f"{arm}_seed{seed}_{set_name}"
    if result_exists(out_dir, EXP_EVAL, rid):
        print(f"[skip] {rid}: record exists", flush=True)
        return None
    model_dir = default_model_dir() if model_dir is None else Path(model_dir)
    path = model_path(model_dir, arm, seed)
    model, saved = load_model(path, device)
    ws2, _, _ = readout_tools()
    timings = {}

    # Frozen decoders on pooled SOURCE train latents (behavior enters here, model frozen).
    t0 = time.perf_counter()
    sources = saved["sources"]
    Z_src, targets_src = [], []
    for name in sources:
        session, context = load(name)
        X_train = neural(session)["train"]
        with session_normalization(model, X_train, context, HISTORY):
            Z_src.append(encode_tokens(model, X_train, context, HISTORY))
        targets_src.append({r: ws2.session_targets(session)[r]["train"] for r in ws2.READOUTS})
    decoders = ws2.fit_pooled_decoders(Z_src, targets_src)
    Z_source_train = np.concatenate(Z_src)
    timings["source_decoders_s"] = time.perf_counter() - t0

    per_session, failed, splits = {}, {}, {}
    for name in session_sets()[set_name]:
        try:
            session, context = load(name)
        except FileNotFoundError as err:
            failed[name] = f"missing: {err}"
            continue
        splits[name] = session["splits"]
        per_session[name], t = evaluate_session(model, arm, session, context, decoders, Z_source_train,
                                                device, seed, unseen=set_name in UNSEEN, cfg=cfg)
        timings.update({f"{name}/{k}": v for k, v in t.items()})
        m = per_session[name]["model"]
        line = (f"  {name}: I_pred {m['bound_test']:.3f}, refit vel "
                f"{m['refit_probe']['velocity']['r2_mean']:+.3f}, frozen vel "
                f"{m['frozen_pooled_decoder']['velocity']['r2_mean']:+.3f}")
        if "adapter" in per_session[name]:
            line += f", adapter I_pred {per_session[name]['adapter']['bound_test']:.3f}"
        print(line, flush=True)

    config = {"arm": arm, "seed": int(seed), "set": set_name, "history_lags": HISTORY,
              "model_cfg": dict(cfg), "prep": PREP.key_dict(), "model_path": str(path),
              "factorized_critic": True, "bound": "mean-latent InfoNCE, batches of 512, seed = run seed",
              "adapter": ({"draws": ADAPTER_DRAWS, "score_batches": ADAPTER_SCORE_BATCHES,
                           "haar_seed": ADAPTER_SEED + int(seed), "readin_training": "fit_readin pretrained"}
                          if arm == "set" and set_name in UNSEEN else None)}
    metrics = {"sessions": per_session, "failed": failed, "training": saved["info"]}
    record = make_record(EXP_EVAL, rid, config, metrics,
                         sessions={"source": list(sources), "target": list(per_session)},
                         splits=splits, timings=timings)
    out = write_record(record, out_dir)
    print(f"{rid} -> {out}", flush=True)
    return out


def run_linear(name, seed, device, out_dir, cfg=CFG):
    """Per-session linear CPIC (benchmark recipe, DCA init), evaluated like the pooled models."""
    from cpic.evaluation import encode, heldout_bounds
    from cpic.models import use_factorized_critic
    from cpic.multisession import fit_standard
    use_factorized_critic(True)
    rid = f"{name}_seed{seed}"
    if result_exists(out_dir, EXP_LINEAR, rid):
        print(f"[skip] {rid}: record exists", flush=True)
        return None
    ws2, refit_probes, _ = readout_tools()
    session = get_session(name, PREP)
    X = neural(session)
    t0 = time.perf_counter()
    model = fit_standard(X["train"], device, seed, cfg)
    train_s = time.perf_counter() - t0
    Z = {s: encode(model, X[s]) for s in SEGMENTS}
    targets = ws2.session_targets(session)
    metrics = {"n_units": int(X["train"].shape[1]),
               "bound_test": bound_mean(model, Z["test"], model.critic, seed, cfg),
               "bound_test_sampled": heldout_bounds(model, X["test"], cfg["batch_size"],
                                                    seed=seed)["I_predictive_mean"],
               "refit_probe": refit_probes(Z, {r: targets[r] for r in ws2.READOUTS})}
    set_of = {n: s for s, names in session_sets().items() for n in names}
    config = {"session": name, "set": set_of.get(name), "seed": int(seed), "model_cfg": dict(cfg),
              "prep": PREP.key_dict(), "use_dca_init": True, "factorized_critic": True}
    record = make_record(EXP_LINEAR, rid, config, metrics, sessions={"target": [name]},
                         splits={name: session["splits"]}, timings={"train_s": train_s})
    out = write_record(record, out_dir)
    print(f"{rid}: I_pred {metrics['bound_test']:.3f}, refit vel "
          f"{metrics['refit_probe']['velocity']['r2_mean']:+.3f} -> {out}", flush=True)
    return out


def run_cost(device, out_dir, cfg=CFG, n_steps=COST_STEPS, skip=COST_SKIP, session_name=COST_SESSION):
    """Gate (c): median joint-phase step time of set / stats vs linear CPIC on the same data."""
    import torch
    from cpic.models import use_factorized_critic
    from cpic.multisession import make_cpic, seed_everything
    from cpic.set_encoder import (_session_tensors, build_encoder, make_set_cpic,
                                  time_training_steps, window_tokens)
    use_factorized_critic(True)
    rid = "cost"
    if result_exists(out_dir, EXP_COST, rid):
        print(f"[skip] {rid}: record exists", flush=True)
        return None
    session, context = load(session_name)
    X = neural(session)["train"]
    T, B = cfg["T"], cfg["batch_size"]
    n_windows = len(X) - 2 * T
    starts = np.random.default_rng(0).integers(0, n_windows, size=(n_steps, B))
    X_t = torch.as_tensor(X, device=device)
    activity, ctx = _session_tensors([X], [context], HISTORY, device)
    offsets = torch.arange(2 * T, device=device)
    results = {}
    for arm in ("linear", "set", "stats"):
        seed_everything(0)
        if arm == "linear":
            model = make_cpic(X.shape[1], device, cfg)

            def batch(i):
                w = X_t[torch.as_tensor(starts[i], device=device)[:, None] + offsets]
                return w[:, :T], w[:, T:]
        else:
            model = make_set_cpic(build_encoder(arm, [X], [context], cfg["ydim"], HISTORY), device, cfg)

            def batch(i):
                tok = window_tokens(activity[0], ctx[0], torch.as_tensor(starts[i], device=device), T)
                return tok[:, :T], tok[:, T:]
        times = time_training_steps(model, batch, n_steps, cfg["lr"])
        results[arm] = {"median_s": float(np.median(times[skip:])), "mean_s": float(np.mean(times[skip:])),
                        "p90_s": float(np.quantile(times[skip:], 0.9)), "n_timed": int(len(times) - skip),
                        "n_parameters": int(sum(p.numel() for p in model.parameters()))}
        print(f"{arm}: median {results[arm]['median_s'] * 1e3:.1f} ms/step", flush=True)
        del model
    for arm in ("set", "stats"):
        results[arm]["ratio_to_linear"] = results[arm]["median_s"] / results["linear"]["median_s"]
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() and str(device).startswith("cuda") else "cpu"
    metrics = {"per_arm": results, "r_c": results["set"]["ratio_to_linear"],
               "gate_c_pass": bool(results["set"]["ratio_to_linear"] <= COST_THRESHOLD),
               "threshold": COST_THRESHOLD, "device_name": gpu, "n_units": int(X.shape[1])}
    config = {"session": session_name, "n_steps": n_steps, "skip": skip, "batch_size": B,
              "factorized_critic": True, "history_lags": HISTORY, "model_cfg": dict(cfg)}
    out = write_record(make_record(EXP_COST, rid, config, metrics, sessions={"target": [session_name]}),
                       out_dir)
    print(f"r_c = {metrics['r_c']:.2f} (gate (c) {'PASS' if metrics['gate_c_pass'] else 'FAIL'}) -> {out}")
    return out


# --------------------------------------------------------------------------------------------
# Summary: the amendment's gates
# --------------------------------------------------------------------------------------------

def bootstrap_ci(values, n_boot=N_BOOT, seed=BOOT_SEED, level=0.95):
    """Percentile bootstrap over sessions of the mean (amendment section 6)."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return [np.nan, np.nan]
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    a = (1 - level) / 2
    return [float(np.quantile(means, a)), float(np.quantile(means, 1 - a))]


def paired(a, b):
    """{session: value} x 2 -> describe the per-session difference a - b (finite in both only)."""
    from scipy import stats
    common = sorted(s for s in a if s in b and np.isfinite(a[s]) and np.isfinite(b[s]))
    dropped = sorted(set(a) ^ set(b) | {s for s in set(a) & set(b) if s not in common})
    d = np.array([a[s] - b[s] for s in common])
    out = {"n": len(d), "sessions": common, "dropped": dropped, "deltas": d.tolist(),
           "mean": float(d.mean()) if len(d) else np.nan, "ci95": bootstrap_ci(d),
           "n_positive": int((d > 0).sum())}
    if len(d):
        out["sign_test_p"] = float(stats.binomtest(int((d > 0).sum()), len(d)).pvalue)
    if len(d) >= 10:
        out["wilcoxon_p"] = float(stats.wilcoxon(d).pvalue)
    return out


def _get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return np.nan
        d = d[k]
    return d if d is not None else np.nan


def seed_means(records, arm, set_name, *keys, part="model"):
    """{session: mean over seeds} of metrics.sessions[s][part][keys...]."""
    vals = {}
    for r in records:
        if r["config"]["arm"] != arm or r["config"]["set"] != set_name:
            continue
        for s, m in r["metrics"]["sessions"].items():
            vals.setdefault(s, []).append(float(_get(m, part, *keys)))
    return {s: float(np.mean(v)) for s, v in vals.items()}


def few_shot_means(records, arm, set_name, k, rep, readout="velocity"):
    vals = {}
    for r in records:
        if r["config"]["arm"] != arm or r["config"]["set"] != set_name:
            continue
        for s, m in r["metrics"]["sessions"].items():
            vals.setdefault(s, []).append(float(_get(m, "few_shot", k, rep, readout, "r2_mean")))
    return {s: float(np.mean(v)) for s, v in vals.items()}


def linear_means(linear_records, set_name, *keys):
    vals = {}
    for r in linear_records:
        if r["config"].get("set") == set_name:
            vals.setdefault(r["config"]["session"], []).append(float(_get(r["metrics"], *keys)))
    return {s: float(np.mean(v)) for s, v in vals.items()}


def summarize_records(records, linear_records=(), cost_records=(), ws3_records=()):
    I = ("bound_test",)
    REFIT = ("refit_probe", "velocity", "r2_mean")
    FROZEN = ("frozen_pooled_decoder", "velocity", "r2_mean")
    out = {"complete": {}}
    for arm in ARMS:
        for set_name in SETS:
            out["complete"][f"{arm}/{set_name}"] = sorted(
                r["config"]["seed"] for r in records if r["config"]["arm"] == arm and r["config"]["set"] == set_name)
    full = all(v == list(SEEDS) for v in out["complete"].values())

    # (a) primary: within-session, set - stats.
    a_I = paired(seed_means(records, "set", "within", *I), seed_means(records, "stats", "within", *I))
    a_R = paired(seed_means(records, "set", "within", *REFIT), seed_means(records, "stats", "within", *REFIT))
    a_pass = bool(a_I["n"] and a_R["n"] and a_I["ci95"][0] > 0 and a_R["ci95"][0] > 0)
    out["gate_a"] = {"delta_I_pred": a_I, "delta_refit_velocity_r2": a_R, "pass": a_pass}

    # (b): zero-shot set vs adapter under the same frozen set critic.
    out["gate_b"] = {}
    for set_name in UNSEEN:
        d = paired(seed_means(records, "set", set_name, *I),
                   seed_means(records, "set", set_name, *I, part="adapter"))
        d["pass"] = bool(d["n"] and d["mean"] >= 0)
        out["gate_b"][set_name] = d

    # (c): cost.
    cost = [r["metrics"] for r in cost_records]
    out["gate_c"] = ({"r_c": cost[0]["r_c"], "pass": cost[0]["gate_c_pass"], "device": cost[0]["device_name"],
                      "per_arm": cost[0]["per_arm"]} if cost else {"pass": None})

    gates = (a_pass, out["gate_b"]["indy"]["pass"], out["gate_c"]["pass"])
    if not full or out["gate_c"]["pass"] is None:
        verdict = "INCOMPLETE"
    elif not a_pass:
        verdict = "NOT WORTH PURSUING: (a) failed"
    else:
        verdict = "WORTH PURSUING" if all(gates) else "NOT WORTH PURSUING: " + ", ".join(
            g for g, ok in zip(("(a)", "(b)", "(c)"), gates) if not ok) + " failed"
    out["verdict"] = verdict
    out["scope"] = {"loco": out["gate_b"]["loco"]["pass"], "perich": out["gate_b"]["perich"]["pass"]}

    # Secondary endpoints (no decision).
    sec = {}
    for set_name in UNSEEN:
        sec[f"{set_name}/zero_shot_I_pred set-stats"] = paired(seed_means(records, "set", set_name, *I),
                                                               seed_means(records, "stats", set_name, *I))
        sec[f"{set_name}/refit_velocity set-stats"] = paired(seed_means(records, "set", set_name, *REFIT),
                                                             seed_means(records, "stats", set_name, *REFIT))
        sec[f"{set_name}/refit_velocity set-adapter"] = paired(
            seed_means(records, "set", set_name, *REFIT), seed_means(records, "set", set_name, *REFIT, part="adapter"))
        for k in ("0.5min", "1min", "2min", "5min", "full"):
            fs = {arm: few_shot_means(records, arm, set_name, k, "model_frozen") for arm in ARMS}
            sec[f"{set_name}/few_shot_{k} set-stats"] = paired(fs["set"], fs["stats"])
            for rep in ("pca", "raw_units"):
                sec[f"{set_name}/few_shot_{k} set-{rep}"] = paired(
                    fs["set"], few_shot_means(records, "set", set_name, k, rep))
    for set_name in SETS:
        sec[f"{set_name}/frozen_velocity set-stats"] = paired(seed_means(records, "set", set_name, *FROZEN),
                                                              seed_means(records, "stats", set_name, *FROZEN))
        if linear_records:
            sec[f"{set_name}/I_pred set-linear"] = paired(seed_means(records, "set", set_name, *I),
                                                          linear_means(linear_records, set_name, *I))
            sec[f"{set_name}/refit_velocity set-linear"] = paired(
                seed_means(records, "set", set_name, *REFIT), linear_means(linear_records, set_name, *REFIT))
    out["secondary"] = sec

    # WS3, descriptive only (amendment section 9): its 8 targets are WS8 training sessions.
    if ws3_records:
        ws3 = {}
        for r in ws3_records:
            if r["config"].get("setting") != "session":
                continue
            v = _get(r["metrics"], "arms", "pretrained_M128", "stages", "rotation", "frozen_decoder",
                     "velocity", "r2_mean")
            ws3.setdefault(r["config"]["target"], []).append(float(v))
        ws8 = seed_means(records, "set", "within", *FROZEN)
        out["ws3_descriptive"] = {
            "note": "not like-for-like: WS3 targets are WS8 training sessions; WS3 uses a single-session critic",
            "per_session": {t: {"ws3_frozen_velocity": float(np.mean(v)), "ws8_set_within_frozen_velocity": ws8.get(t)}
                            for t, v in sorted(ws3.items())}}
    return out


def _fmt(x, f="{:+.3f}"):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f.format(x)


def print_summary(summary):
    def line(name, d):
        extra = f", Wilcoxon p={d['wilcoxon_p']:.3g}" if "wilcoxon_p" in d else ""
        print(f"  {name}: mean Δ {_fmt(d['mean'])} [{_fmt(d['ci95'][0])}, {_fmt(d['ci95'][1])}], "
              f"{d['n_positive']}/{d['n']} positive{extra}"
              + (f"; dropped {d['dropped']}" if d["dropped"] else ""))
    print("# WS8 set encoder (PREREG WS8 amendment)")
    print(f"seeds per cell: {summary['complete']}")
    g = summary["gate_a"]
    print(f"\n(a) within-session, set − stats → {'PASS' if g['pass'] else 'FAIL'}")
    line("held-out I_pred (own critic)", g["delta_I_pred"])
    line("refit velocity R²", g["delta_refit_velocity_r2"])
    print("\n(b) zero-shot set − adapter, held-out I_pred under the frozen set critic")
    for set_name, d in summary["gate_b"].items():
        line(f"{set_name} ({'PASS' if d['pass'] else 'FAIL'})", d)
    c = summary["gate_c"]
    print(f"\n(c) cost r_c = {_fmt(c.get('r_c'), '{:.2f}')} on {c.get('device', '—')} → "
          f"{ {True: 'PASS', False: 'FAIL', None: 'not measured'}[c['pass']] }")
    print(f"\nVERDICT: {summary['verdict']}   scope: Loco {summary['scope']['loco']}, "
          f"Perich {summary['scope']['perich']}")
    print("\nSecondary (no decision):")
    for name, d in summary["secondary"].items():
        if d["n"]:
            line(name, d)
    if "ws3_descriptive" in summary:
        print(f"\nWS3 descriptive ({summary['ws3_descriptive']['note']}):")
        for t, v in summary["ws3_descriptive"]["per_session"].items():
            print(f"  {t}: WS3 {_fmt(v['ws3_frozen_velocity'])}, WS8 set (within) "
                  f"{_fmt(v['ws8_set_within_frozen_velocity'])}")


def summarize(results_dir):
    from cpic.results import to_jsonable
    root = Path(results_dir)
    get = lambda exp: load_records(root, exp) if (root / exp).exists() else []
    summary = summarize_records(get(EXP_EVAL), get(EXP_LINEAR), get(EXP_COST), get("ws3_alignment"))
    print_summary(summary)
    path = root / "ws8_summary.json"
    path.write_text(json.dumps(to_jsonable(summary), indent=1))
    print(f"\nwrote {path}")
    return summary


# --------------------------------------------------------------------------------------------
# NERSC command files
# --------------------------------------------------------------------------------------------

UV = "uv run --extra dca python experiments/nov23/ws8_set_encoder.py"
TAIL = "--device cuda --out results/nov23"


def nersc_commands():
    sets = session_sets()
    return {
        "ws8_train": [f"{UV} train --arm {a} --seed {s} {TAIL}" for a in ARMS for s in SEEDS],
        "ws8_eval": [f"{UV} evaluate --arm {a} --seed {s} --set {e} {TAIL}"
                     for e in ("indy", "within", "loco", "perich") for a in ARMS for s in SEEDS],
        "ws8_linear": [f"{UV} linear --session {n} --seed {s} {TAIL}"
                       for e in SETS for n in sets[e] for s in SEEDS],
        "ws8_cost": [f"{UV} cost {TAIL}"],
    }


def write_commands(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for stem, lines in nersc_commands().items():
        path = directory / f"{stem}_commands.txt"
        path.write_text(f"# WS8 ({stem}). Generated by: python experiments/nov23/ws8_set_encoder.py "
                        f"make-commands {directory}\n" + "\n".join(lines) + "\n")
        print(f"wrote {len(lines)} commands to {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", default=str(REPO_ROOT / "results" / "nov23"))
    common.add_argument("--device", default="auto")
    common.add_argument("--model-dir", default=None, help="default $SCRATCH/cpic-ws8-models")
    t = sub.add_parser("train", parents=[common])
    t.add_argument("--arm", choices=ARMS, required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--max-steps", type=int, default=None, help="debug only")
    e = sub.add_parser("evaluate", parents=[common])
    e.add_argument("--arm", choices=ARMS, required=True)
    e.add_argument("--seed", type=int, required=True)
    e.add_argument("--set", choices=SETS, required=True)
    li = sub.add_parser("linear", parents=[common])
    li.add_argument("--session", required=True)
    li.add_argument("--seed", type=int, required=True)
    sub.add_parser("cost", parents=[common])
    sub.add_parser("prepare")
    s = sub.add_parser("summarize")
    s.add_argument("results_dir")
    m = sub.add_parser("make-commands")
    m.add_argument("directory")
    args = parser.parse_args(argv)

    if args.command == "prepare":
        return prepare()
    if args.command == "summarize":
        return summarize(args.results_dir)
    if args.command == "make-commands":
        return write_commands(args.directory)
    from cpic.utils.helpers import resolve_device
    device = resolve_device(args.device)
    if args.command == "train":
        return run_train(args.arm, args.seed, device, args.out, args.model_dir, max_steps=args.max_steps)
    if args.command == "evaluate":
        return run_evaluate(args.arm, args.seed, args.set, device, args.out, args.model_dir)
    if args.command == "linear":
        return run_linear(args.session, args.seed, device, args.out)
    return run_cost(device, args.out)


if __name__ == "__main__":
    main()
