"""
WS5: the powered predictor test (5a), the Loco replication of Gate 3 (5b), and exploratory
mechanism analyses (5c). Pre-registration: experiments/nov23/PREREG.md, WS5 amendment.
Design and rationale: experiments/nov23/ws5/DESIGN.md.

This is a thin driver around the Nov 9 code, so 5a is an exact replication:
    - every transfer run is ``transfer_sessions.run_pair``, UNCHANGED (same arms, readouts,
      preprocessing, CPIC benchmark config, seeds 0-2);
    - sessions are loaded with the Nov 9 loader (``load_sabes_session``, electrode
      representation, region M1, 50 ms bins), located by ``registry.session_path`` after the
      registry's lockbox guard;
    - the predictor test is ``transfer_sessions.cross_session_table`` + ``predictor_tests``,
      with the Nov 9 rule; only the source / target set and the readout are arguments.

Records use the shared schema (cpic.results); ``metrics`` holds the run_pair output plus
``source_session`` / ``target_session``, i.e. exactly a Nov 9 run dict.

    <out>/ws5_predictor/<source>__<target>__seed<k>.json   5a  (Indy source -> Indy dev)
    <out>/ws5_loco/<source>__<target>__seed<k>.json        5b  (Loco source -> Loco)
    <out>/ws5_mechanism/<source>__<target>__seed<k>.json   5c  (ablation + latent dynamics)
    <out>/ws5/electrode_rates/electrode_rates_<name>.json  rate-correlation control (Nov 9 script)

Subcommands (all from the repo root with PYTHONPATH=src):
    design                                   print the binding session lists
    rates --sessions NAME [NAME ...]         training-split electrode rates (electrode_rates.py)
    check-channels                           Loco/Indy M1 channel names vs the source (5b.2)
    transfer --source S --target T --seed k  one run_pair record (5a or 5b, by subject)
    mechanism --source S --target T --seed k one 5c record
    make-commands                            NERSC command files for pack_runs.py
    summarize-predictor | summarize-loco | summarize-mechanism
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experiments" / "cross_session"))  # transfer_sessions & co.

import transfer_sessions as ts  # noqa: E402
from cpic.evaluation import encode  # noqa: E402
from cpic.exp_utils import registry  # noqa: E402
from cpic.exp_utils.registry import PrepConfig, lockbox_guard, parse_session_name, session_roles  # noqa: E402
from cpic.exp_utils.sessions import SessionPreprocessor, chronological_splits  # noqa: E402
from cpic.multisession import BENCHMARK, fit_readin, fit_standard, transformed_encoder_state  # noqa: E402
from cpic.results import load_records, make_record, result_exists, write_record  # noqa: E402
from transfer_common import fit_source_decoders, score_decoders  # noqa: E402

INDY_SOURCE = "indy_20160627_01"
JUN30 = "indy_20160630_01"
SEEDS = (0, 1, 2)
EXPERIMENTS = {"indy": "ws5_predictor", "loco": "ws5_loco"}
MECHANISM = "ws5_mechanism"
RATES_SUBDIR = Path("ws5") / "electrode_rates"
READOUTS = ("velocity", "position_restandardized")
PREDICTOR_PRIMARY = "position_restandardized"   # 5a.4: exact replication of the Nov 9 test
LOCO_PRIMARY = "velocity"                       # 5b.5: PREREG §0.5
GATE3_CORE = ("refine_random", "refine_fresh")  # the Nov 9 pre-registered Gate 3 controls
GATE3_WS5 = GATE3_CORE + ("zero_shot_target_norm", "refine_pretrained_shuffled")
STABILITY_PSEUDOCOUNT_HZ = 0.5                  # 5c.1
N_STABILITY_GROUPS = 4
SHIFT_MM = 15.0                                 # 5c.4 (= inventory.WORKSPACE_SHIFT_MM)
NERSC_OUT = "results/nov23"


# ----------------------------------------------------------------------------- sessions

def design(roles=None):
    """The binding WS5 session lists, from session_roles.json and names only."""
    roles = roles or session_roles()
    if roles is None:
        raise FileNotFoundError("experiments/nov23/session_roles.json is missing")
    lockbox = set(roles["indy"]["lockbox"])
    indy_targets = [s for s in roles["indy"]["dev"] if s != INDY_SOURCE and s not in lockbox]
    loco = sorted(roles["loco"]["replication"], key=lambda n: (parse_session_name(n).date, n))
    out = {"predictor": {"source": INDY_SOURCE, "targets": indy_targets},
           "loco": {"source": loco[0], "targets": loco[1:]}}   # 5b.1: earliest Loco session
    every = [out["predictor"]["source"], *indy_targets, *loco]
    if lockbox & set(every):
        raise RuntimeError("a lockbox session entered the WS5 design")
    return out


def all_sessions(d=None):
    d = d or design()
    return [d["predictor"]["source"], *d["predictor"]["targets"], d["loco"]["source"], *d["loco"]["targets"]]


def experiment_for(source):
    subject = parse_session_name(source).subject
    if subject not in EXPERIMENTS:
        raise ValueError(f"WS5 transfer is defined for Indy and Loco sources, not {subject!r}")
    return EXPERIMENTS[subject]


def load_electrode_session(name):
    """
    The Nov 9 loader (``load_sabes_session``: electrode representation, M1, 50 ms bins) on the
    registry's file for ``name``. The lockbox guard runs before any file is touched.
    """
    lockbox_guard(name)
    return registry.load_raw(name, PrepConfig(representation="electrode", region="M1",
                                              bin_width_s=ts.BIN_WIDTH_S))


def check_pair(source, target):
    if source == target:
        raise ValueError("source and target are the same session")
    a, b = parse_session_name(source), parse_session_name(target)
    if (a.dataset, a.subject) != (b.dataset, b.subject):
        raise ValueError(f"{source} -> {target}: electrode correspondence only exists within one array")


# ----------------------------------------------------------------------------- 5a / 5b runs

def run_id(source, target, seed):
    return f"{source}__{target}__seed{seed}"


def run_transfer(source, target, seed, out, device, cfg=BENCHMARK, use_dca=True,
                 loader=load_electrode_session):
    """One ``run_pair`` record (5a for an Indy source, 5b for a Loco source). Skips existing."""
    check_pair(source, target)
    experiment, rid = experiment_for(source), run_id(source, target, seed)
    if result_exists(out, experiment, rid):
        print(f"{experiment}/{rid}: exists, skipping", flush=True)
        return None
    t0 = time.perf_counter()
    session_a, session_b = loader(source), loader(target)
    load_s = time.perf_counter() - t0
    result = ts.run_pair(session_a, session_b, device, seed, cfg=cfg, use_dca=use_dca)
    result.update({"source_session": source, "target_session": target})
    result["timings"]["load_s"] = load_s
    record = make_record(
        experiment, rid,
        config={"function": "transfer_sessions.run_pair", "source": source, "target": target,
                "seed": seed, "cfg": cfg, "use_dca": use_dca, "source_dropout": 0.0,
                "loader": "load_sabes_session(electrode, M1, 0.05 s)"},
        metrics=result, sessions={"source": [source], "target": [target]},
        splits=result["splits"], timings=result["timings"])
    path = write_record(record, out)
    arms = result["arms"]
    print(f"{rid}: zero-shot / refined frozen R² velocity "
          f"{arms['zero_shot_target_norm']['frozen_source_decoder']['velocity']['r2_mean']:+.3f} / "
          f"{arms['refine_pretrained']['frozen_source_decoder']['velocity']['r2_mean']:+.3f} -> {path}",
          flush=True)
    return path


def transfer_runs(out, experiment):
    """Nov 9-format run dicts (the ``metrics`` of every record)."""
    if not (Path(out) / experiment).exists():
        return []
    return [rec["metrics"] for rec in load_records(out, experiment)]


def complete_targets(runs, source, targets, seeds=SEEDS):
    """Targets with every seed present, and the ones missing (5a.5: listed, never dropped silently)."""
    have = {(r["target_session"], r["seed"]) for r in runs if r["source_session"] == source}
    complete = [t for t in targets if all((t, s) in have for s in seeds)]
    return complete, [t for t in targets if t not in complete]


# ----------------------------------------------------------------------------- 5c: mechanism

def train_rates(counts, splits):
    train = counts[splits.segment("train")]
    return train.sum(axis=0) / (len(train) * ts.BIN_WIDTH_S)


def stability_groups(rate_a, rate_b, n_groups=N_STABILITY_GROUPS, pseudo=STABILITY_PSEUDOCOUNT_HZ):
    """s_j = |ln((r_B + c) / (r_A + c))|; groups of (near-)equal size, Q1 = most stable."""
    s = np.abs(np.log((np.asarray(rate_b, float) + pseudo) / (np.asarray(rate_a, float) + pseudo)))
    order = np.argsort(s, kind="stable")
    return s, [np.sort(g) for g in np.array_split(order, n_groups)]


def zero_columns(X, columns):
    X = np.array(X, copy=True)
    X[:, columns] = 0.0
    return X


def fit_var1(Z, ridge=1e-6):
    """Least-squares A in z_{t+1} = A z_t on centered latents (one contiguous segment)."""
    Z = np.asarray(Z, float) - np.asarray(Z, float).mean(axis=0)
    X, Y = Z[:-1], Z[1:]
    gram = X.T @ X
    gram += ridge * np.trace(gram) / len(gram) * np.eye(len(gram))
    return np.linalg.solve(gram, X.T @ Y).T


def one_step_r2(A, Z, mean):
    """Pooled one-step-ahead R² of latents Z (centered with ``mean``) under dynamics A."""
    Zc = np.asarray(Z, float) - mean
    residual = Zc[1:] - Zc[:-1] @ A.T
    target = Zc[1:] - Zc[1:].mean(axis=0)
    return float(1 - (residual ** 2).sum() / (target ** 2).sum())


def dynamics_summary(A):
    eig = np.linalg.eigvals(A)
    M = A - np.eye(len(A))
    return {"eigenvalues": [[float(e.real), float(e.imag)] for e in sorted(eig, key=lambda e: (-abs(e), e.imag))],
            "spectral_radius": float(np.abs(eig).max()),
            "mean_abs_eigenvalue": float(np.abs(eig).mean()),
            "rotation_index": float(np.linalg.norm((M - M.T) / 2) / np.linalg.norm(M))}


def eigenvalue_distance(A, B):
    """Hungarian-matched mean |lambda_A - lambda_B| (invariant to similarity transforms)."""
    from scipy.optimize import linear_sum_assignment
    ea, eb = np.linalg.eigvals(A), np.linalg.eigvals(B)
    cost = np.abs(ea[:, None] - eb[None, :])
    rows, cols = linear_sum_assignment(cost)
    return float(cost[rows, cols].mean())


def run_mechanism(session_a, session_b, device, seed, cfg=BENCHMARK, use_dca=True):
    """
    5c.1 test-time leave-group-out ablation by rate stability, and 5c.3 latent dynamics, for one
    pair and seed. Source fit and target preprocessing follow ``run_pair`` line for line.
    """
    names_a = [session_a["chan_names"][c] for c in session_a["channel"]]
    names_b = [session_b["chan_names"][c] for c in session_b["channel"]]
    if names_a != names_b:
        raise ValueError("Electrode columns of the two sessions do not refer to the same channels")
    splits_a = chronological_splits(len(session_a["counts"]), **ts.SPLIT)
    splits_b = chronological_splits(len(session_b["counts"]), **ts.SPLIT)
    counts_a, counts_b = session_a["counts"], session_b["counts"]
    pre_a = SessionPreprocessor(bin_width_s=ts.BIN_WIDTH_S, min_rate_hz=ts.MIN_RATE_HZ)
    pre_a.fit(counts_a[splits_a.segment("train")])
    keep = pre_a.keep
    pre_b = SessionPreprocessor(bin_width_s=ts.BIN_WIDTH_S, min_rate_hz=None)
    pre_b.fit(counts_b[splits_b.segment("train")], keep=keep)
    X_a, X_b = ts.segments(counts_a, splits_a, pre_a), ts.segments(counts_b, splits_b, pre_b)
    targets_a, targets_b = ts.targets_for(session_a, splits_a), ts.targets_for(session_b, splits_b)
    test_targets_b = {k: v["test"] for k, v in targets_b.items()}

    t0 = time.perf_counter()
    source = fit_standard(X_a["train"], device, seed, cfg, use_dca=use_dca)
    Z_a = {s: encode(source, X_a[s]) for s in ts.SEGMENTS}
    decoders = fit_source_decoders(Z_a["train"], {k: v["train"] for k, v in targets_a.items()})
    refined, _ = fit_readin(X_b["train"], device, seed, "pretrained", source_critic=source.critic,
                            cfg=cfg, init_encoder_state=transformed_encoder_state(source.encoder))
    fit_s = time.perf_counter() - t0
    models = {"zero_shot": source, "refined": refined}

    rate_a = train_rates(counts_a, splits_a)[keep]
    rate_b = train_rates(counts_b, splits_b)[keep]
    stability, groups = stability_groups(rate_a, rate_b)
    rng = np.random.default_rng(seed + 50000)
    random_groups = [np.sort(rng.choice(len(stability), size=len(g), replace=False)) for g in groups]
    conditions = {"none": np.array([], dtype=int),
                  **{f"stability_q{k + 1}": g for k, g in enumerate(groups)},
                  **{f"random_q{k + 1}": g for k, g in enumerate(random_groups)}}
    ablation = {}
    for model_name, model in models.items():
        ablation[model_name] = {}
        for cond, cols in conditions.items():
            scores = score_decoders(decoders, encode(model, zero_columns(X_b["test"], cols)), test_targets_b)
            ablation[model_name][cond] = {m: scores[m]["r2_mean"] for m in scores}

    A_src = fit_var1(Z_a["train"])
    dynamics = {"source": {**dynamics_summary(A_src),
                           "one_step_r2_own": one_step_r2(A_src, Z_a["test"], Z_a["train"].mean(axis=0))}}
    for model_name, model in models.items():
        Z = {s: encode(model, X_b[s]) for s in ts.SEGMENTS}
        A_own, mean = fit_var1(Z["train"]), Z["train"].mean(axis=0)
        r2_own, r2_src = one_step_r2(A_own, Z["test"], mean), one_step_r2(A_src, Z["test"], mean)
        dynamics[model_name] = {**dynamics_summary(A_own),
                                "eigenvalue_distance_to_source": eigenvalue_distance(A_own, A_src),
                                "one_step_r2_own": r2_own, "one_step_r2_source_dynamics": r2_src,
                                "source_dynamics_r2_ratio": r2_src / r2_own if r2_own > 0 else float("nan")}

    keep_a = rate_a >= ts.MIN_RATE_HZ
    return {
        "seed": int(seed), "cfg": cfg, "ablation": ablation, "dynamics": dynamics,
        "electrodes": {
            "n_source_kept": int(keep.sum()),
            "group_sizes": [int(len(g)) for g in groups],
            "group_mean_stability": [float(stability[g].mean()) for g in groups],
            "stability": stability.tolist(),
            "fraction_rate_change_over_2x": float(np.mean(stability > np.log(2))),
            "silent_in_target_train": int((rate_b == 0).sum()),
            "rate_correlation": float(np.corrcoef(rate_a[keep_a], rate_b[keep_a])[0, 1]),
        },
        "timings": {"fit_s": fit_s},
        "splits": {"source": splits_a.as_dict(), "target": splits_b.as_dict()},
        "behavior_conventions": {"source": ts.behavior_conventions(session_a, splits_a),
                                 "target": ts.behavior_conventions(session_b, splits_b)},
    }


def run_mechanism_record(source, target, seed, out, device, cfg=BENCHMARK, use_dca=True,
                         loader=load_electrode_session):
    check_pair(source, target)
    rid = run_id(source, target, seed)
    if result_exists(out, MECHANISM, rid):
        print(f"{MECHANISM}/{rid}: exists, skipping", flush=True)
        return None
    t0 = time.perf_counter()
    session_a, session_b = loader(source), loader(target)
    load_s = time.perf_counter() - t0
    result = run_mechanism(session_a, session_b, device, seed, cfg=cfg, use_dca=use_dca)
    result.update({"source_session": source, "target_session": target})
    result["timings"]["load_s"] = load_s
    record = make_record(MECHANISM, rid,
                         config={"function": "ws5_replication.run_mechanism", "source": source,
                                 "target": target, "seed": seed, "cfg": cfg, "use_dca": use_dca,
                                 "stability_pseudocount_hz": STABILITY_PSEUDOCOUNT_HZ,
                                 "n_stability_groups": N_STABILITY_GROUPS},
                         metrics=result, sessions={"source": [source], "target": [target]},
                         splits=result["splits"], timings=result["timings"])
    path = write_record(record, out)
    print(f"{MECHANISM}/{rid} -> {path}", flush=True)
    return path


# ----------------------------------------------------------------------------- rates & channels

def compute_rates(names, rates_dir):
    import electrode_rates  # the Nov 9 script, unchanged
    rates_dir = Path(rates_dir)
    rates_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        lockbox_guard(name)
        path = rates_dir / f"electrode_rates_{name}.json"
        if path.exists():
            print(f"{name}: exists, skipping", flush=True)
            continue
        stats = electrode_rates.electrode_rates(registry.session_path(name))
        path.write_text(json.dumps(stats))
        print(f"{name}: {len(stats['train_rate_hz'])} M1 electrodes, {stats['duration_s'] / 60:.1f} min -> {path}",
              flush=True)


def check_channels(rates_dir, d=None):
    """5b.2: every target's M1 channel names must equal its source's (metadata only)."""
    d = d or design()
    report = {}
    for key in ("predictor", "loco"):
        source = d[key]["source"]
        path = Path(rates_dir) / f"electrode_rates_{source}.json"
        ref = json.loads(path.read_text())["chan_names"] if path.exists() else None
        entry = {"source": source, "n_channels": None if ref is None else len(ref),
                 "ok": [], "mismatch": [], "missing": [] if ref is not None else [source]}
        for target in d[key]["targets"]:
            p = Path(rates_dir) / f"electrode_rates_{target}.json"
            if not p.exists() or ref is None:
                entry["missing"].append(target)
                continue
            names = json.loads(p.read_text())["chan_names"]
            (entry["ok"] if names == ref else entry["mismatch"]).append(target)
        report[key] = entry
        print(f"{key}: source {source} ({entry['n_channels']} M1 channels) | ok {len(entry['ok'])} | "
              f"EXCLUDED (names differ) {entry['mismatch']} | missing rate files {entry['missing']}")
    return report


# ----------------------------------------------------------------------------- statistics helpers

def sign_test(n_pos, n):
    from scipy.stats import binomtest
    return float(binomtest(n_pos, n, 0.5).pvalue) if n else float("nan")


def wilcoxon_p(x):
    from scipy.stats import wilcoxon
    x = np.asarray(x, float)
    return float(wilcoxon(x).pvalue) if len(x) >= 10 and np.any(x != 0) else None


def frozen(arm, metric):
    return arm["frozen_source_decoder"][metric]["r2_mean"]


def seed_mean_gaps(runs, targets, metric, arm, control):
    """Per target: mean over seeds of (arm - control) frozen-decoder R²."""
    out = {}
    for t in targets:
        group = [r for r in runs if r["target_session"] == t]
        if group:
            out[t] = float(np.mean([frozen(r["arms"][arm], metric) - frozen(r["arms"][control], metric)
                                    for r in group]))
    return out


def gate3_reading(runs, targets, metric):
    """5b.4: refine_pretrained - control > 0 (seed means) in every target, per control."""
    per_control = {}
    for control in GATE3_WS5:
        gaps = seed_mean_gaps(runs, targets, metric, "refine_pretrained", control)
        n_pos = sum(g > 0 for g in gaps.values())
        per_control[control] = {"gaps": gaps, "n_positive": int(n_pos), "n": len(gaps),
                                "all_positive": bool(gaps) and n_pos == len(gaps),
                                "mean_gap": float(np.mean(list(gaps.values()))) if gaps else float("nan"),
                                "sign_test_p": sign_test(n_pos, len(gaps))}
    complete = all(per_control[c]["n"] == len(targets) for c in GATE3_WS5) and len(targets) > 0
    core = complete and all(per_control[c]["all_positive"] for c in GATE3_CORE)
    ws5 = complete and all(per_control[c]["all_positive"] for c in GATE3_WS5)
    return {"metric": metric, "controls": per_control, "complete": complete,
            "core_pass": bool(core), "ws5_pass": bool(ws5)}


def percentile_rank(value, values):
    values = np.asarray([v for v in values if v is not None and np.isfinite(v)], float)
    if value is None or not np.isfinite(value) or values.size == 0:
        return None
    return float(100 * (np.sum(values < value) + 0.5 * np.sum(values == value)) / values.size)


def fmt(x, spec="+.3f"):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else format(x, spec)


# ----------------------------------------------------------------------------- summaries

def predictor_block(runs, rates_dir, source, targets, label):
    out = {}
    for metric in (PREDICTOR_PRIMARY, "velocity"):
        role = "PRIMARY" if metric == PREDICTOR_PRIMARY else "SECONDARY"
        rows = ts.cross_session_table(runs, rates_dir, metric=metric, source=source, targets=targets)
        tests, verdict = ts.predictor_tests(rows)
        print(f"\n### {label}: predictor test, {metric} ({role}), n={len(rows)} targets")
        print("| target | days | silent | critic bound | rate corr | zero-shot R² | refined R² | fresh R² |\n"
              "|---|---|---|---|---|---|---|---|")
        for r in sorted(rows, key=lambda r: r["days_apart"]):
            print(f"| {r['target']} | {r['days_apart']:+d} | {r['silent_electrodes']} | "
                  f"{r['critic_bound_zero_shot']:+.3f} | {fmt(r['rate_correlation'])} | "
                  f"{r['zero_shot_r2']:+.3f} | {r['refined_r2']:+.3f} | {r['fresh_r2']:+.3f} |")
        for name, t in tests.items():
            print(f"Spearman {name}: rho {t['rho']:+.3f}, permutation p {t['p']:.4f} (n={t['n_sessions']})")
        print(f"Verdict ({metric}): " + ("not computable (need >= 4 targets with every predictor)"
                                         if verdict is None else ("SUPPORTED" if verdict else "NOT SUPPORTED")))
        out[metric] = {"role": role, "rows": rows, "tests": tests, "verdict": verdict}
    return out


def nov9_reproduction(runs, nov9_dir, source):
    """Re-run vs Nov 9 seed means for the 8 Nov 9 targets (reproducibility check only)."""
    old = [json.loads(p.read_text()) for p in sorted(Path(nov9_dir).glob("transfer_*.json"))]
    old_rows = {r["target"]: r for r in ts.cross_session_table(old, source=source)}
    new_rows = {r["target"]: r for r in ts.cross_session_table(runs, source=source, targets=list(old_rows))}
    print("\n### Reproduction of the Nov 9 runs (re-standardized position, seed means)")
    print("| target | zero-shot Nov 9 → WS5 | refined Nov 9 → WS5 | critic bound Nov 9 → WS5 |\n|---|---|---|---|")
    out = {}
    for t in sorted(set(old_rows) & set(new_rows)):
        o, n = old_rows[t], new_rows[t]
        out[t] = {k: [o[k], n[k]] for k in ("zero_shot_r2", "refined_r2", "critic_bound_zero_shot")}
        print(f"| {t} | {o['zero_shot_r2']:+.3f} → {n['zero_shot_r2']:+.3f} | {o['refined_r2']:+.3f} → "
              f"{n['refined_r2']:+.3f} | {o['critic_bound_zero_shot']:+.3f} → {n['critic_bound_zero_shot']:+.3f} |")
    return out


def summarize_predictor(out, rates_dir, nov9_dir=None):
    d = design()["predictor"]
    runs = transfer_runs(out, EXPERIMENTS["indy"])
    complete, missing = complete_targets(runs, d["source"], d["targets"])
    print(f"## 5a powered predictor test: {d['source']} -> {len(complete)}/{len(d['targets'])} Indy dev "
          f"targets complete (3 seeds)." + (f" MISSING/INCOMPLETE: {missing}" if missing else ""))
    summary = {"source": d["source"], "complete": complete, "missing": missing,
               "tests": predictor_block([r for r in runs if r["target_session"] in complete], rates_dir,
                                        d["source"], complete, "5a")}
    if nov9_dir and Path(nov9_dir).exists():
        summary["nov9_reproduction"] = nov9_reproduction(runs, nov9_dir, d["source"])
    path = Path(out) / "ws5" / "predictor_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=1))
    print(f"-> {path}")
    return summary


def summarize_loco(out, rates_dir):
    d = design()["loco"]
    runs = [r for r in transfer_runs(out, EXPERIMENTS["loco"]) if r["source_session"] == d["source"]]
    complete, missing = complete_targets(runs, d["source"], d["targets"])
    runs = [r for r in runs if r["target_session"] in complete]
    print(f"## 5b Loco Gate 3: {d['source']} -> {len(complete)}/{len(d['targets'])} targets complete."
          + (f" MISSING/EXCLUDED: {missing}" if missing else ""))
    summary = {"source": d["source"], "complete": complete, "missing": missing, "gate3": {}}
    for metric in (LOCO_PRIMARY, PREDICTOR_PRIMARY):
        role = "PRIMARY" if metric == LOCO_PRIMARY else "SECONDARY"
        reading = gate3_reading(runs, complete, metric)
        summary["gate3"][metric] = {"role": role, **reading}
        print(f"\n### Gate 3 on Loco, {metric} ({role})")
        print("| target | " + " | ".join(f"Δ vs {c}" for c in GATE3_WS5) + " |\n|---|" + "---|" * len(GATE3_WS5))
        for t in complete:
            print(f"| {t} | " + " | ".join(fmt(reading['controls'][c]['gaps'].get(t)) for c in GATE3_WS5) + " |")
        for c in GATE3_WS5:
            e = reading["controls"][c]
            print(f"refine_pretrained − {c}: positive in {e['n_positive']}/{e['n']} sessions, mean "
                  f"{fmt(e['mean_gap'])}, exact sign test p {fmt(e['sign_test_p'], '.4f')}")
        status = (f"all {len(complete)} targets" if not missing else
                  f"PROVISIONAL: {len(complete)} targets, {len(missing)} missing or excluded")
        print(f"Nov 9 core rule (random, fresh): {'PASS' if reading['core_pass'] else 'FAIL'} | "
              f"WS5 rule (+ zero-shot, shuffled): {'PASS' if reading['ws5_pass'] else 'FAIL'} [{status}]")
    summary["predictor_descriptive"] = predictor_block(runs, rates_dir, d["source"], complete,
                                                       "5b (descriptive, n<10)")
    path = Path(out) / "ws5" / "loco_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=1))
    print(f"-> {path}")
    return summary


def inventory_shifts(inventory_dir):
    path = Path(inventory_dir) / "inventory_summary.json" if inventory_dir else None
    if path is None or not path.exists():
        return {}
    return {r["name"]: r.get("workspace_shift_mm") for r in json.loads(path.read_text())}


def workspace_shift(run, inventory):
    """5c.4: inventory value for Indy when present, else the same quantity from the run record."""
    shift = inventory.get(run["target_session"])
    if shift is not None and run["source_session"] == INDY_SOURCE:
        return float(shift), "inventory"
    conv = run["behavior_conventions"]
    a, b = np.asarray(conv["source"]["cursor_train_mean"][:2]), np.asarray(conv["target"]["cursor_train_mean"][:2])
    return float(np.linalg.norm(b - a)), "run_record"


def mechanism_table(mech_runs, targets):
    """Per target seed means of the 5c.1 ablation deltas and 5c.3 dynamics readouts."""
    rows = {}
    for t in targets:
        group = [r for r in mech_runs if r["target_session"] == t]
        if not group:
            continue
        row = {"n_seeds": len(group)}
        for model in ("zero_shot", "refined"):
            for metric in READOUTS:
                for cond in group[0]["ablation"][model]:
                    if cond == "none":
                        continue
                    row[f"{model}:{metric}:{cond}"] = float(np.mean(
                        [r["ablation"][model][cond][metric] - r["ablation"][model]["none"][metric] for r in group]))
            for key in ("eigenvalue_distance_to_source", "source_dynamics_r2_ratio", "rotation_index",
                        "spectral_radius", "one_step_r2_own", "one_step_r2_source_dynamics"):
                vals = np.array([r["dynamics"][model][key] for r in group], dtype=float)
                row[f"dyn:{model}:{key}"] = float(vals[np.isfinite(vals)].mean()) if np.isfinite(vals).any() else float("nan")
        row["dyn:source:rotation_index"] = float(np.mean([r["dynamics"]["source"]["rotation_index"] for r in group]))
        row["fraction_rate_change_over_2x"] = float(np.mean([r["electrodes"]["fraction_rate_change_over_2x"]
                                                             for r in group]))
        rows[t] = row
    return rows


def transfer_outcomes(runs, source, targets):
    """Per target seed-mean zero-shot / refined / gain for both readouts, plus critic bound etc."""
    out = {}
    for metric in READOUTS:
        for r in ts.cross_session_table(runs, metric=metric, source=source, targets=targets):
            row = out.setdefault(r["target"], {k: r[k] for k in ("days_apart", "silent_electrodes",
                                                                 "critic_bound_zero_shot", "target_duration_min")})
            row[f"zero_shot:{metric}"] = r["zero_shot_r2"]
            row[f"refined:{metric}"] = r["refined_r2"]
            row[f"gain:{metric}"] = r["refined_r2"] - r["zero_shot_r2"]
    return out


def ablation_section(mech, label):
    print(f"\n### 5c.1 {label}: test-time electrode-group ablation (Δ frozen R² vs intact; seed means)")
    out = {}
    for model in ("zero_shot", "refined"):
        for metric in READOUTS:
            q1 = [m[f"{model}:{metric}:stability_q1"] for m in mech.values()]
            q4 = [m[f"{model}:{metric}:stability_q4"] for m in mech.values()]
            r1 = [m[f"{model}:{metric}:random_q1"] for m in mech.values()]
            means = {c: float(np.mean([m[f"{model}:{metric}:{c}"] for m in mech.values()]))
                     for c in [f"stability_q{k + 1}" for k in range(N_STABILITY_GROUPS)]
                     + [f"random_q{k + 1}" for k in range(N_STABILITY_GROUPS)]}
            d14, d1r = np.subtract(q1, q4), np.subtract(q1, r1)
            entry = {"mean_delta": means, "n_sessions": len(q1),
                     "q1_minus_q4": {"n_negative": int((d14 < 0).sum()), "mean": float(d14.mean()),
                                     "sign_test_p": sign_test(int((d14 < 0).sum()), len(d14)),
                                     "wilcoxon_p": wilcoxon_p(d14)},
                     "q1_minus_random_q1": {"n_negative": int((d1r < 0).sum()), "mean": float(d1r.mean()),
                                            "sign_test_p": sign_test(int((d1r < 0).sum()), len(d1r)),
                                            "wilcoxon_p": wilcoxon_p(d1r)}}
            out[f"{model}:{metric}"] = entry
            print(f"{model:9s} {metric:24s} " + " ".join(f"{c}={v:+.3f}" for c, v in means.items()))
            print(f"    Q1−Q4 (negative = stable electrodes matter more): {entry['q1_minus_q4']['n_negative']}/"
                  f"{len(q1)} sessions, mean {d14.mean():+.3f}, sign p {entry['q1_minus_q4']['sign_test_p']:.3f}, "
                  f"Wilcoxon p {fmt(entry['q1_minus_q4']['wilcoxon_p'], '.3f')}")
    return out


def dynamics_section(mech, outcomes, label):
    print(f"\n### 5c.3 {label}: latent dynamics vs transfer (exploratory Spearman across sessions)")
    keys = ("dyn:zero_shot:eigenvalue_distance_to_source", "dyn:zero_shot:source_dynamics_r2_ratio",
            "dyn:refined:eigenvalue_distance_to_source", "dyn:refined:source_dynamics_r2_ratio",
            "dyn:zero_shot:rotation_index")
    out = {}
    shared = [t for t in mech if t in outcomes]
    for key in keys:
        for metric in READOUTS:
            for outcome in ("zero_shot", "refined", "gain"):
                x = [mech[t][key] for t in shared]
                y = [outcomes[t][f"{outcome}:{metric}"] for t in shared]
                ok = [i for i in range(len(x)) if np.isfinite(x[i])]
                if len(ok) < 4:
                    continue
                rho, p = ts.permutation_spearman([x[i] for i in ok], [y[i] for i in ok])
                out[f"{outcome}:{metric} ~ {key}"] = {"rho": rho, "p": p, "n": len(ok)}
                print(f"{outcome}:{metric} ~ {key}: rho {fmt(rho)}, p {fmt(p, '.3f')} (n={len(ok)})")
    return out


def jun30_section(mech, outcomes, rows_pos, shifts):
    print(f"\n### 5c.2 Jun 30 ({JUN30}) diagnostics: value and percentile rank among the Indy targets")
    rate_corr = {r["target"]: r["rate_correlation"] for r in rows_pos}
    features = {
        "rate_correlation": rate_corr,
        "silent_electrodes": {t: o["silent_electrodes"] for t, o in outcomes.items()},
        "critic_bound_zero_shot": {t: o["critic_bound_zero_shot"] for t, o in outcomes.items()},
        "workspace_shift_mm": shifts,
        "fraction_rate_change_over_2x": {t: m["fraction_rate_change_over_2x"] for t, m in mech.items()},
        "eigenvalue_distance_zero_shot": {t: m["dyn:zero_shot:eigenvalue_distance_to_source"] for t, m in mech.items()},
        "source_dynamics_r2_ratio_zero_shot": {t: m["dyn:zero_shot:source_dynamics_r2_ratio"] for t, m in mech.items()},
        "rescue_remove_q4_zero_shot_velocity": {t: m["zero_shot:velocity:stability_q4"] for t, m in mech.items()},
        "rescue_remove_q4_refined_velocity": {t: m["refined:velocity:stability_q4"] for t, m in mech.items()},
        **{f"{o}:{m}": {t: v[f"{o}:{m}"] for t, v in outcomes.items()} for o in ("zero_shot", "refined") for m in READOUTS},
    }
    out = {}
    for name, values in features.items():
        v = values.get(JUN30)
        rank = percentile_rank(v, list(values.values()))
        out[name] = {"value": v, "percentile_rank": rank, "n": len(values)}
        print(f"{name:40s} {fmt(v):>8s}  rank {fmt(rank, '.0f'):>4s} pct of {len(values)}")
    return out


def stratified_section(runs, rates_dir, source, targets, shifts):
    print(f"\n### 5c.4 Workspace-shift stratified reanalysis (shifted = > {SHIFT_MM:g} mm from the source)")
    from scipy.stats import mannwhitneyu
    shifted = [t for t in targets if shifts.get(t) is not None and shifts[t] > SHIFT_MM]
    unshifted = [t for t in targets if t not in shifted]
    print(f"shifted ({len(shifted)}): " + ", ".join(f"{t} {shifts[t]:.0f} mm" for t in shifted))
    out = {"shifted": shifted, "unshifted": unshifted, "shift_mm": shifts, "strata": {}}
    for metric in READOUTS:
        rows = {r["target"]: r for r in ts.cross_session_table(runs, rates_dir, metric=metric, source=source,
                                                               targets=targets)}
        for outcome in ("zero_shot_r2", "refined_r2"):
            a = [rows[t][outcome] for t in shifted if t in rows]
            b = [rows[t][outcome] for t in unshifted if t in rows]
            p = float(mannwhitneyu(a, b, alternative="two-sided").pvalue) if len(a) >= 2 and len(b) >= 2 else None
            out["strata"][f"{outcome}:{metric}"] = {"shifted_mean": float(np.mean(a)) if a else None,
                                                     "unshifted_mean": float(np.mean(b)) if b else None,
                                                     "mannwhitney_p": p}
            print(f"{outcome}:{metric}: shifted {fmt(np.mean(a) if a else None)} (n={len(a)}) vs unshifted "
                  f"{fmt(np.mean(b) if b else None)} (n={len(b)}), Mann–Whitney p {fmt(p, '.3f')}")
        sub = [rows[t] for t in unshifted if t in rows]
        tests, verdict = ts.predictor_tests(sub)
        out[f"predictor_unshifted:{metric}"] = {"tests": tests, "verdict": verdict, "n": len(sub)}
        primary = tests.get("zero_shot_r2 ~ critic_bound_zero_shot")
        print(f"predictor test on unshifted targets ({metric}, n={len(sub)}): "
              + ("n/a" if primary is None else f"rho {fmt(primary['rho'])}, p {fmt(primary['p'], '.3f')}")
              + f" -> {'n/a' if verdict is None else ('rule met' if verdict else 'rule not met')} (exploratory)")
    return out


def summarize_mechanism(out, rates_dir, inventory_dir=None):
    print("## 5c mechanism analyses: EXPLORATORY / post hoc (no decision rule)")
    d = design()
    inventory = inventory_shifts(inventory_dir)
    mech_runs = transfer_runs(out, MECHANISM)
    summary = {}
    for key, experiment in (("predictor", EXPERIMENTS["indy"]), ("loco", EXPERIMENTS["loco"])):
        source, targets = d[key]["source"], d[key]["targets"]
        label = "Indy" if key == "predictor" else "Loco"
        runs = [r for r in transfer_runs(out, experiment) if r["source_session"] == source]
        mech = mechanism_table([r for r in mech_runs if r["source_session"] == source], targets)
        outcomes = transfer_outcomes(runs, source, targets) if runs else {}
        shifts = {}
        for r in runs:
            shifts.setdefault(r["target_session"], workspace_shift(r, inventory))
        shift_source = {t: s[1] for t, s in shifts.items()}
        shifts = {t: s[0] for t, s in shifts.items()}
        section = {"n_mechanism_targets": len(mech), "n_transfer_targets": len(outcomes),
                   "shift_source": shift_source}
        if mech:
            section["ablation"] = ablation_section(mech, label)
            if outcomes:
                section["dynamics"] = dynamics_section(mech, outcomes, label)
        if runs:
            transfer_targets = sorted({r["target_session"] for r in runs})
            if key == "predictor" and JUN30 in outcomes:
                rows_pos = ts.cross_session_table(runs, rates_dir, source=source, targets=transfer_targets)
                section["jun30"] = jun30_section(mech, outcomes, rows_pos, shifts)
            section["workspace"] = stratified_section(runs, rates_dir, source, transfer_targets, shifts)
        summary[label] = section
    path = Path(out) / "ws5" / "mechanism_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=1, default=float))
    print(f"-> {path}")
    return summary


# ----------------------------------------------------------------------------- NERSC commands

def nersc_commands(seeds=SEEDS, out=NERSC_OUT):
    d = design()
    py = "uv run python experiments/nov23/ws5_replication.py"
    rates = [f"{py} rates --sessions {n} --rates-dir {out}/{RATES_SUBDIR.as_posix()}" for n in all_sessions(d)]

    def pairs(kind, key):
        return [f"{py} {kind} --source {d[key]['source']} --target {t} --seed {s} --device cuda --out {out}"
                for t in d[key]["targets"] for s in seeds]
    return {"ws5_rates": rates,
            "ws5_predictor": pairs("transfer", "predictor"),
            "ws5_loco": pairs("transfer", "loco"),
            "ws5_mechanism_indy": pairs("mechanism", "predictor"),
            "ws5_mechanism_loco": pairs("mechanism", "loco")}


PACKING = {  # name: (runs per GPU, wall time per array task)
    "ws5_rates": (8, "02:00:00"),
    "ws5_predictor": (4, "03:00:00"),
    "ws5_loco": (4, "04:00:00"),
    "ws5_mechanism_indy": (4, "02:00:00"),
    "ws5_mechanism_loco": (4, "02:00:00"),
}


def write_commands(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, commands in nersc_commands().items():
        path = directory / f"{name}_commands.txt"
        path.write_text(f"# WS5 {name}: {len(commands)} commands. Generated by\n"
                        f"# PYTHONPATH=src python experiments/nov23/ws5_replication.py make-commands\n"
                        + "\n".join(commands) + "\n")
        paths[name] = path
        print(f"wrote {len(commands)} commands to {path}")
    return paths


# ----------------------------------------------------------------------------- CLI

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("design")
    p = sub.add_parser("rates")
    p.add_argument("--sessions", nargs="+", default=None, help="default: every WS5 session")
    p.add_argument("--rates-dir", default=str(REPO_ROOT / NERSC_OUT / RATES_SUBDIR))
    p = sub.add_parser("check-channels")
    p.add_argument("--rates-dir", default=str(REPO_ROOT / NERSC_OUT / RATES_SUBDIR))
    p.add_argument("--write", default=str(REPO_ROOT / NERSC_OUT / "ws5" / "channel_check.json"))
    for kind in ("transfer", "mechanism"):
        p = sub.add_parser(kind)
        p.add_argument("--source", required=True)
        p.add_argument("--target", required=True)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--device", default="auto")
        p.add_argument("--out", default=str(REPO_ROOT / NERSC_OUT))
        p.add_argument("--no-dca", action="store_true", help="Debug only: skip DCA initialization")
    p = sub.add_parser("make-commands")
    p.add_argument("--dir", default=str(REPO_ROOT / "scripts" / "nersc"))
    for kind in ("summarize-predictor", "summarize-loco", "summarize-mechanism"):
        p = sub.add_parser(kind)
        p.add_argument("--out", default=str(REPO_ROOT / NERSC_OUT))
        p.add_argument("--rates-dir", default=None, help="default: <out>/ws5/electrode_rates")
        if kind == "summarize-predictor":
            p.add_argument("--nov9-dir", default=str(REPO_ROOT / "results" / "transfer_sessions"),
                           help="Nov 9 transfer_*.json, for the reproduction check (skipped if absent)")
        if kind == "summarize-mechanism":
            p.add_argument("--inventory", default=str(REPO_ROOT / NERSC_OUT / "inventory"))
    args = parser.parse_args(argv)

    if args.cmd == "design":
        print(json.dumps(design(), indent=1))
    elif args.cmd == "rates":
        compute_rates(args.sessions or all_sessions(), args.rates_dir)
    elif args.cmd == "check-channels":
        report = check_channels(args.rates_dir)
        Path(args.write).parent.mkdir(parents=True, exist_ok=True)
        Path(args.write).write_text(json.dumps(report, indent=1))
    elif args.cmd in ("transfer", "mechanism"):
        from cpic.utils.helpers import resolve_device
        fn = run_transfer if args.cmd == "transfer" else run_mechanism_record
        fn(args.source, args.target, args.seed, args.out, resolve_device(args.device), use_dca=not args.no_dca)
    elif args.cmd == "make-commands":
        write_commands(args.dir)
    else:
        rates_dir = args.rates_dir or str(Path(args.out) / RATES_SUBDIR)
        if args.cmd == "summarize-predictor":
            summarize_predictor(args.out, rates_dir, args.nov9_dir)
        elif args.cmd == "summarize-loco":
            summarize_loco(args.out, rates_dir)
        else:
            summarize_mechanism(args.out, rates_dir, args.inventory)


if __name__ == "__main__":
    main()
