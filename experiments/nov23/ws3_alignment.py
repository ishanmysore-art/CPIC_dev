"""
WS3: alignment without correspondence. Can the frozen source critic SELECT the right orientation?

PREREG.md section 3 (and its WS3 amendment). A target population with no unit correspondence
gets the read-in

    z = C Q S^-1 P (g * (x - m)) + mu

where S^-1 P (x - m) are the target's own whitened top-d PCs (unlabeled training data), C and
mu color them to the source latent moments, Q is orthogonal and g is a per-feature gain
(1 unless the gain stage runs). For every Q the training latents have exactly the source
mean and covariance, so the critic can only prefer one Q over another through temporal
structure. The method:

    1. draw M Haar-random Q (O(d), nested: M=8 uses the first 8 of the 128 draws)
    2. select the Q with the highest frozen source critic bound on target training data
    3. refine Q (rotation only, expm(A - A^T) Q) against the same frozen critic
    4. optionally refine a per-feature gain with Q fixed

Arms (per critic in {pretrained, random}, per M in {1, 8, 32, 128}):
    {critic}_M{M}          select-then-refine (pre-registered primary method; M=1 = random selection)
    {critic}_M{M}_top{k}   refine the k best-scoring starts, keep the best refined bound
                           (secondary, added by the WS3 amendment)
References (simultaneous recordings only; use source latents, so never a method):
    oracle                 Procrustes Q* in whitened coordinates (ceiling of the family) and
                           its refinement under the pretrained critic (does the critic's
                           optimum drift away from Q*?)
    nearest_candidate      the drawn candidate closest to Q*, refined (refinement ceiling
                           given perfect selection)

Neural-only alignment, selection and training. Behavior (or the synthetic Lorenz state)
enters only through frozen-decoder and refit-probe readouts.

    python experiments/nov23/ws3_alignment.py synthetic --seed 0
    python experiments/nov23/ws3_alignment.py pseudo --overlap 0 --partition-seed 0 --seed 0
    python experiments/nov23/ws3_alignment.py prepare            # once, before the session runs
    python experiments/nov23/ws3_alignment.py session --target indy_20160622_01 --seed 0
    python experiments/nov23/ws3_alignment.py summarize results/nov23
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experiments" / "cross_session"))

from cpic import results  # noqa: E402
from cpic.evaluation import encode, latent_agreement  # noqa: E402
from cpic.identifiability import (  # noqa: E402
    apply_readin, canonical_readin, critic_bound_under_transform, haar_orthogonal, latent_color,
    oracle_rotation, pca_whiten, refine_readin, rotation_distance, score_rotations,
    select_rotation, whitened_pca,
)
from cpic.multisession import BENCHMARK, fit_standard, random_critic_like  # noqa: E402
from cpic.utils.helpers import resolve_device  # noqa: E402
from transfer_common import behavior_targets, fit_source_decoders, refit_probes, score_decoders  # noqa: E402

EXPERIMENT = "ws3_alignment"
BASIN_EXPERIMENT = "ws3_basin180"
SOURCE_SESSION = "indy_20160627_01"
MS = (1, 8, 32, 128)
CRITICS = ("pretrained", "random")
WITHIN_DEG = 60.0          # selection accuracy: every plane within 60 degrees of Q* (PREREG section 3)
GATE_R2, CONTROL_R2 = 0.8, 0.5
LORENZ_SYMMETRY = np.diag([-1.0, -1.0, 1.0])  # (x, y, z) -> (-x, -y, z) leaves the Lorenz equations unchanged


# ---------------------------------------------------------------------------
# Problems: source/target arrays for each setting
# ---------------------------------------------------------------------------

def synthetic_problem(args):
    from synthetic_two_population import DATA_DT, lorenz, observe, split_and_center
    from cpic.exp_utils.sessions import chronological_splits
    rng = np.random.default_rng(args.seed)
    latent = lorenz(args.n_samples)
    splits = chronological_splits(len(latent), fractions=(0.7, 0.1, 0.2), gap=30)
    X1 = split_and_center(observe(latent, args.n_units, args.noise_std, rng), splits)
    X2 = split_and_center(observe(latent, args.n_units, args.noise_std, rng), splits)
    Y = {s: latent[splits.segment(s)] for s in ("train", "val", "test")}
    return {"X_src": X1, "X_tgt": X2, "Y_src": Y, "Y_tgt": Y, "bin_width_s": DATA_DT,
            "simultaneous": True, "true_latent": Y, "splits": splits.as_dict(),
            "cfg": dict(BENCHMARK, ydim=args.ydim, epochs=args.epochs),
            "run_id": f"synthetic_s{args.seed}",
            "meta": {"setting": "synthetic", "n_units": args.n_units, "noise_std": args.noise_std,
                     "n_samples": args.n_samples}}


def pseudo_problem(args):
    from pseudo_pop import BIN_WIDTH_S, load_population
    from cpic.exp_utils.registry import session_path
    from cpic.multisession import population_partitions
    data = args.data or str(session_path(SOURCE_SESSION))
    X, Y, splits = load_population(data, "corrected")
    idx1, idx2 = population_partitions(X["train"].shape[1], args.overlap,
                                       np.random.default_rng(args.partition_seed))
    return {"X_src": {s: x[:, idx1] for s, x in X.items()},
            "X_tgt": {s: x[:, idx2] for s, x in X.items()},
            "Y_src": Y, "Y_tgt": Y, "bin_width_s": BIN_WIDTH_S, "simultaneous": True,
            "splits": splits.as_dict(), "cfg": dict(BENCHMARK),
            "run_id": f"pseudo_ov{args.overlap:g}_p{args.partition_seed}_s{args.seed}",
            "meta": {"setting": "pseudo", "overlap": args.overlap, "partition_seed": args.partition_seed,
                     "data": Path(data).name, "P1_units": idx1, "P2_units": idx2,
                     "n_shared": int(len(np.intersect1d(idx1, idx2)))}}


UNIT_PREP = dict(representation="unit", fixed_coordinates=False)


def cached_session(name, prep):
    """
    Read the registry cache if ``prepare`` filled it; otherwise load without writing, so packed
    array tasks never race to write the same cache file.
    """
    from cpic.exp_utils.registry import cache_dir, cache_key, get_session
    path = cache_dir() / f"{name}_{prep.representation}_{cache_key(name, prep)}.npz"
    if not path.exists():
        print(f"warning: no cache for {name}; loading without caching (run `ws3_alignment.py prepare`)",
              flush=True)
    return get_session(name, prep, use_cache=path.exists())


def prepare(args):
    """Fill the registry cache for the source and every target, once, before the array job."""
    from cpic.exp_utils.registry import PrepConfig, get_session
    prep = PrepConfig(**UNIT_PREP)
    for name in [args.source] + args.targets:
        session = get_session(name, prep)
        print(f"{name}: {session['X']['train'].shape[1]} units, {session['n_bins']} bins", flush=True)


def session_problem(args):
    from cpic.exp_utils.registry import PrepConfig
    prep = PrepConfig(**UNIT_PREP)
    src, tgt = cached_session(args.source, prep), cached_session(args.target, prep)
    return {"X_src": src["X"], "X_tgt": tgt["X"],
            "Y_src": {s: src["Y"][s]["cursor_pos"] for s in ("train", "val", "test")},
            "Y_tgt": {s: tgt["Y"][s]["cursor_pos"] for s in ("train", "val", "test")},
            "bin_width_s": prep.bin_width_s, "simultaneous": False,
            "splits": {"source": src["splits"].as_dict(), "target": tgt["splits"].as_dict()},
            "cfg": dict(BENCHMARK), "prep": prep.key_dict(),
            "run_id": f"session_{args.target}_s{args.seed}",
            "sessions": {"source": [args.source], "target": [args.target]},
            "meta": {"setting": "session", "source": args.source, "target": args.target,
                     "n_units_source": int(src["X"]["train"].shape[1]),
                     "n_units_target": int(tgt["X"]["train"].shape[1])}}


PROBLEMS = {"synthetic": synthetic_problem, "pseudo": pseudo_problem, "session": session_problem}


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

def lorenz_symmetric_latents(Z_src, latent):
    """
    Source latents mapped through the Lorenz symmetry, expressed in source coordinates:
    z -> B^-1 (S (B z + c) - c), with (B, c) the least-squares map from source latents to the
    Lorenz state on train. Readout only: the true state never enters alignment.
    """
    fit = LinearRegression().fit(Z_src["train"], latent["train"])
    B, c = fit.coef_, fit.intercept_
    B_inv = np.linalg.pinv(B)
    return {s: ((z @ B.T + c) @ LORENZ_SYMMETRY.T - c) @ B_inv.T for s, z in Z_src.items()}


def variance_weighted_r2(reference, estimate):
    return float(r2_score(reference, estimate, multioutput="variance_weighted"))


class Run:
    """Everything a read-in readout needs, computed once per run."""

    def __init__(self, problem, device, seed, args):
        self.problem, self.device, self.seed, self.args = problem, device, seed, args
        cfg = self.cfg = problem["cfg"]
        self.T, self.d, self.batch = cfg["T"], cfg["ydim"], cfg["batch_size"]
        t0 = time.perf_counter()
        self.source = fit_standard(problem["X_src"]["train"], device, seed, cfg, use_dca=not args.no_dca)
        self.timings = {"source_fit_s": time.perf_counter() - t0}
        self.Z_src = {s: encode(self.source, problem["X_src"][s]).astype(np.float64) for s in ("train", "test")}
        targets_src = behavior_targets({s: problem["Y_src"][s] for s in ("train", "test")}, problem["bin_width_s"])
        self.test_targets_src = {k: v["test"] for k, v in targets_src.items()}
        self.targets_tgt = behavior_targets({s: problem["Y_tgt"][s] for s in ("train", "test")},
                                            problem["bin_width_s"])
        self.decoders = fit_source_decoders(self.Z_src["train"], {k: v["train"] for k, v in targets_src.items()})
        self.test_targets = {k: v["test"] for k, v in self.targets_tgt.items()}
        self.critics = {"pretrained": self.source.critic,
                        "random": random_critic_like(self.source.critic, seed + 10_000).to(device)}
        X_tgt = problem["X_tgt"]
        self.pca = whitened_pca(X_tgt["train"], self.d)
        self.Y_train = pca_whiten(self.pca, X_tgt["train"])
        self.color = latent_color(self.Z_src["train"])
        self.oracle_Q = (oracle_rotation(self.Y_train, self.Z_src["train"], self.color)
                         if problem["simultaneous"] else None)
        self.symmetric = (lorenz_symmetric_latents(self.Z_src, {s: problem["true_latent"][s] for s in ("train", "test")})
                          if "true_latent" in problem else None)
        self._refined = {}

    def bound(self, Z, critic_name, split_seed_offset=0):
        return critic_bound_under_transform(self.source, None, Z=Z, critic=self.critics[critic_name],
                                            batch_size=self.batch, seed=self.seed + split_seed_offset)

    def readout(self, Q, gain=None):
        """Every readout of the read-in (Q, gain) on the target's test split."""
        X_tgt = self.problem["X_tgt"]
        readin = canonical_readin(self.pca, self.color, Q, gain)
        Z = {s: apply_readin(readin, X_tgt[s]) for s in ("train", "test")}
        out = {"frozen_decoder": score_decoders(self.decoders, Z["test"], self.test_targets),
               "bound_pretrained_critic_test": self.bound(Z["test"], "pretrained"),
               "bound_random_critic_test": self.bound(Z["test"], "random")}
        if self.problem["simultaneous"]:
            out["agreement"] = latent_agreement(Z["train"], self.Z_src["train"], Z["test"], self.Z_src["test"])
            # Point reflection through the source latent mean: preserves the mean and
            # covariance, so the critic can tell it apart only by temporal asymmetry.
            mu = self.color["mean"]
            out["direct_r2_point_reflected"] = variance_weighted_r2(2 * mu - self.Z_src["test"], Z["test"])
            out["vs_oracle"] = rotation_distance(Q, self.oracle_Q, WITHIN_DEG)
        if self.symmetric is not None:
            out["direct_r2_lorenz_symmetric"] = variance_weighted_r2(self.symmetric["test"], Z["test"])
        return out

    def refine(self, critic_name, key, Q0):
        """Rotation-only refinement from Q0, cached by (critic, start key)."""
        cache_key = (critic_name, key)
        if cache_key not in self._refined:
            a = self.args
            out = refine_readin(self.critics[critic_name], self.problem["X_tgt"]["train"], self.pca,
                                self.color, Q0, self.T, self.device, steps=a.steps, lr=a.lr,
                                batch_size=self.batch, seed=self.seed)
            out["bound_train"] = float(score_rotations(
                self.critics[critic_name], self.Y_train, self.color, [out["Q"]], self.T, self.device,
                self.batch, self.seed, self.args.score_batches)[0])
            self._refined[cache_key] = out
        return self._refined[cache_key]

    def gain(self, critic_name, Q):
        a = self.args
        return refine_readin(self.critics[critic_name], self.problem["X_tgt"]["train"], self.pca,
                             self.color, Q, self.T, self.device, steps=0, gain_steps=a.gain_steps,
                             gain_lr=a.gain_lr, batch_size=self.batch, seed=self.seed)

    def stages(self, critic_name, start_Q, refined):
        out = {"start": self.readout(start_Q), "rotation": self.readout(refined["Q"])}
        history = list(refined["history"])
        if self.args.gain_steps > 0:
            g = self.gain(critic_name, refined["Q"])
            out["gain"] = self.readout(refined["Q"], g["gain"])
            out["gain"]["gain_quantiles"] = np.quantile(g["gain"], [0.0, 0.1, 0.5, 0.9, 1.0])
            history += g["history"]
        return out, history


def run_alignment(problem, device, seed, args):
    run = Run(problem, device, seed, args)
    n_cand = max(args.ms)
    rng = np.random.default_rng([seed, 3])
    candidates = [haar_orthogonal(run.d, rng) for _ in range(n_cand)]

    t0 = time.perf_counter()
    scores = {c: score_rotations(run.critics[c], run.Y_train, run.color, candidates, run.T, device,
                                 run.batch, seed, args.score_batches) for c in CRITICS}
    run.timings["scoring_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    arms, histories = {}, {}
    for critic in CRITICS:
        for M in args.ms:
            idx = select_rotation(scores[critic], M)
            refined = run.refine(critic, idx, candidates[idx])
            name = f"{critic}_M{M}"
            stages, histories[name] = run.stages(critic, candidates[idx], refined)
            arms[name] = {"stages": stages, "critic": critic, "M": M, "rule": "select_then_refine",
                          "selected_index": idx, "selection_score": float(scores[critic][idx]),
                          "refined_bound_train": refined["bound_train"]}
            k = min(args.top_k, M)
            if k < 2:
                continue
            top = [int(i) for i in np.argsort(scores[critic][:M])[::-1][:k]]
            post = [run.refine(critic, i, candidates[i])["bound_train"] for i in top]
            best = top[int(np.argmax(post))]
            refined = run.refine(critic, best, candidates[best])
            name = f"{critic}_M{M}_top{k}"
            stages, histories[name] = run.stages(critic, candidates[best], refined)
            arms[name] = {"stages": stages, "critic": critic, "M": M, "rule": f"refine_top{k}_then_select",
                          "selected_index": best, "top_indices": top, "refined_bounds_train": post,
                          "refined_bound_train": refined["bound_train"]}
    run.timings["arms_s"] = time.perf_counter() - t0

    metrics = {"arms": arms, "candidates": {f"{c}_scores": scores[c] for c in CRITICS}}
    t0 = time.perf_counter()
    if problem["simultaneous"]:
        Q_star = run.oracle_Q
        distances = [rotation_distance(Q, Q_star, WITHIN_DEG) for Q in candidates]
        metrics["candidates"].update({
            "max_angle_to_oracle": [x["max_angle_deg"] for x in distances],
            "mean_angle_to_oracle": [x["mean_angle_deg"] for x in distances],
            "det_match": [x["det_match"] for x in distances],
            "within": [x["within"] for x in distances]})
        for c in CRITICS:  # does the critic single out the true orientation among the draws?
            oracle_score = float(score_rotations(run.critics[c], run.Y_train, run.color, [Q_star], run.T,
                                                 device, run.batch, seed, args.score_batches)[0])
            metrics["candidates"][f"{c}_oracle_score"] = oracle_score
            metrics["candidates"][f"{c}_oracle_percentile"] = float(np.mean(scores[c] < oracle_score))
        refined = run.refine("pretrained", "oracle", Q_star)
        stages, histories["oracle"] = run.stages("pretrained", Q_star, refined)
        metrics["oracle"] = {**stages, "refined_bound_train": refined["bound_train"]}
        matched = [i for i, x in enumerate(distances) if x["det_match"]] or list(range(n_cand))
        nearest = min(matched, key=lambda i: distances[i]["mean_angle_deg"])
        refined = run.refine("pretrained", nearest, candidates[nearest])
        stages, histories["nearest_candidate"] = run.stages("pretrained", candidates[nearest], refined)
        metrics["nearest_candidate"] = {**stages, "index": nearest, "refined_bound_train": refined["bound_train"]}
    run.timings["references_s"] = time.perf_counter() - t0

    Z_pca = {s: pca_whiten(run.pca, problem["X_tgt"][s]) for s in ("train", "test")}
    metrics["reference"] = {
        "source_bound_test": run.bound(run.Z_src["test"], "pretrained"),
        "source_frozen_decoder_self": score_decoders(run.decoders, run.Z_src["test"], run.test_targets_src),
        # Refit decoders are invariant to Q (any invertible linear map of the PCs): this is the
        # ceiling for frozen-decoder R² within the read-in family.
        "target_pca_refit_probe": refit_probes(Z_pca, run.targets_tgt),
        "target_pca_explained_variance_ratio": run.pca["explained_variance_ratio"],
        "n_units_source": int(problem["X_src"]["train"].shape[1]),
        "n_units_target": int(problem["X_tgt"]["train"].shape[1]),
    }
    config = {"setting": problem["meta"]["setting"], "seed": seed, "cfg": run.cfg, "ms": list(args.ms),
              "top_k": args.top_k, "steps": args.steps, "lr": args.lr, "gain_steps": args.gain_steps,
              "gain_lr": args.gain_lr, "score_batches": args.score_batches, "within_deg": WITHIN_DEG,
              "no_dca": args.no_dca, "device": str(device), **problem["meta"]}
    if "prep" in problem:
        config["prep"] = problem["prep"]
    return results.make_record(EXPERIMENT, problem["run_id"], config, metrics,
                               sessions=problem.get("sessions"), splits=problem["splits"],
                               timings=run.timings, extra={"histories": histories})


def run_id_for(args):
    if args.setting == "synthetic":
        return f"synthetic_s{args.seed}"
    if args.setting == "pseudo":
        return f"pseudo_ov{args.overlap:g}_p{args.partition_seed}_s{args.seed}"
    return f"session_{args.target}_s{args.seed}"


def run_cli(args):
    run_id = run_id_for(args)
    if results.result_exists(args.out, EXPERIMENT, run_id):
        raise FileExistsError(f"Result already exists: {results.record_path(args.out, EXPERIMENT, run_id)}")
    device = resolve_device(args.device)
    t0 = time.perf_counter()
    problem = PROBLEMS[args.setting](args)
    assert problem["run_id"] == run_id
    if args.source_epochs is not None:
        problem["cfg"]["epochs"] = args.source_epochs
    load_s = time.perf_counter() - t0
    record = run_alignment(problem, device, args.seed, args)
    record["timings"]["load_s"] = load_s
    path = results.write_record(record, args.out)
    arms = record["metrics"]["arms"]
    line = []
    for name in ("pretrained_M1", "pretrained_M128", f"pretrained_M128_top{min(args.top_k, 128)}", "random_M128"):
        if name in arms:
            rot = arms[name]["stages"]["rotation"]
            direct = rot.get("agreement", {}).get("direct_r2", float("nan"))
            line.append(f"{name}: direct {direct:+.3f} vel {rot['frozen_decoder']['velocity']['r2_mean']:+.3f}")
    print(" | ".join(line) + f" -> {path}", flush=True)


# ---------------------------------------------------------------------------
# Summary and the PREREG section 3 decision rule
# ---------------------------------------------------------------------------

def _get(d, *keys, default=np.nan):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def _fmt(values, f="{:+.3f}"):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    return "—" if len(v) == 0 else f.format(np.median(v))


def _pct(flags):
    flags = [bool(x) for x in flags if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return "—" if not flags else f"{np.mean(flags):.0%}"


def gate_b(records, arm="pretrained_M128", control="random_M128", stage="rotation"):
    """
    PREREG section 3: overlap-0 pseudo-populations. Supported iff the seed-median direct latent R²
    of ``arm`` is >= 0.8 in at least 2 of 3 partitions AND the random-critic selector's
    seed-median stays below 0.5 in every partition.
    """
    group = [r for r in records if r["config"].get("setting") == "pseudo" and r["config"]["overlap"] == 0]
    partitions = sorted({r["config"]["partition_seed"] for r in group})
    per = {}
    for p in partitions:
        rows = [r for r in group if r["config"]["partition_seed"] == p]
        med = lambda a: float(np.median([_get(r["metrics"]["arms"], a, "stages", stage, "agreement", "direct_r2")
                                         for r in rows]))
        per[p] = {"n_seeds": len(rows), "method": med(arm), "random_critic": med(control)}
    n_pass = sum(v["method"] >= GATE_R2 for v in per.values())
    controls_fail = all(v["random_critic"] < CONTROL_R2 for v in per.values())
    if len(partitions) < 3:
        verdict = "INCOMPLETE"
    else:
        verdict = "SUPPORTED" if n_pass >= 2 and controls_fail else "NOT SUPPORTED"
    return {"arm": arm, "control": control, "stage": stage, "per_partition": per,
            "n_partitions_pass": n_pass, "random_critic_below_0.5_everywhere": controls_fail,
            "verdict": verdict}


def _stage_dicts(record):
    """{row name: {stage: readout}} for every arm and reference of one record."""
    rows = {name: arm["stages"] for name, arm in record["metrics"]["arms"].items()}
    for ref in ("nearest_candidate", "oracle"):
        if ref in record["metrics"]:
            rows[ref] = {k: v for k, v in record["metrics"][ref].items() if isinstance(v, dict)}
    return rows


def arm_table(records, stages=("start", "rotation", "gain")):
    per_record = [_stage_dicts(r) for r in records]
    first = per_record[0][next(iter(per_record[0]))]["rotation"]
    simultaneous = "agreement" in first
    lorenz = "direct_r2_lorenz_symmetric" in first
    cols = ["arm", "stage", "frozen vel R²", "frozen pos R²", "bound (pretrained critic)"]
    if simultaneous:
        cols += ["direct R²", "point-reflected R²", "Procrustes R²", "CKA", "within 60°", "det match",
                 "mean angle to Q*"]
    if lorenz:
        cols += ["Lorenz-symmetric R²"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for name in per_record[0]:
        for stage in stages:
            readouts = [rows.get(name, {}).get(stage) for rows in per_record]
            readouts = [x for x in readouts if x is not None]
            if not readouts:
                continue
            col = lambda *keys: [_get(x, *keys) for x in readouts]
            cells = [name, stage, _fmt(col("frozen_decoder", "velocity", "r2_mean")),
                     _fmt(col("frozen_decoder", "position", "r2_mean")),
                     _fmt(col("bound_pretrained_critic_test"), "{:.3f}")]
            if simultaneous:
                cells += [_fmt(col("agreement", "direct_r2")), _fmt(col("direct_r2_point_reflected")),
                          _fmt(col("agreement", "procrustes_r2")), _fmt(col("agreement", "cka"), "{:.3f}"),
                          _pct(col("vs_oracle", "within")), _pct(col("vs_oracle", "det_match")),
                          _fmt(col("vs_oracle", "mean_angle_deg"), "{:.0f}°")]
            if lorenz:
                cells += [_fmt(col("direct_r2_lorenz_symmetric"))]
            print("| " + " | ".join(cells) + " |")


def summarize_alignment(records):
    out = {}
    for setting in ("synthetic", "pseudo"):
        group = [r for r in records if r["config"].get("setting") == setting]
        keys = sorted({r["config"].get("overlap", -1) for r in group})
        for key in keys:
            rows = [r for r in group if r["config"].get("overlap", -1) == key]
            label = setting if setting == "synthetic" else f"pseudo overlap {key:g}"
            print(f"\n## {label} ({len(rows)} runs; medians over runs)")
            cands = [r["metrics"]["candidates"] for r in rows]
            print(f"candidates within 60° per plane of Q* (base rate): "
                  f"{np.mean([np.mean(c['within']) for c in cands]):.4f}; det match: "
                  f"{np.mean([np.mean(c['det_match']) for c in cands]):.2f}; "
                  "Q* scores above this fraction of the 128 draws (median): "
                  + ", ".join(f"{c} {np.median([x[f'{c}_oracle_percentile'] for x in cands]):.0%}"
                              for c in CRITICS))
            arm_table(rows)
    pseudo = [r for r in records if r["config"].get("setting") == "pseudo"]
    if pseudo:
        print("\n## Gate B (PREREG section 3): overlap 0, M=128, rotation stage")
        primary = gate_b(records)
        for p, v in primary["per_partition"].items():
            print(f"partition {p}: method {v['method']:+.3f} | random-critic selector {v['random_critic']:+.3f} "
                  f"({v['n_seeds']} seeds, seed medians)")
        print(f"PRIMARY (select-then-refine, pre-registered): {primary['verdict']} "
              f"({primary['n_partitions_pass']}/3 partitions >= {GATE_R2}; random below {CONTROL_R2} "
              f"everywhere: {primary['random_critic_below_0.5_everywhere']})")
        out["gate_b_primary"] = primary
        top = [a for a in pseudo[0]["metrics"]["arms"] if a.startswith("pretrained_M128_top")]
        for arm in top:
            sec = gate_b(records, arm=arm, control=arm.replace("pretrained", "random"))
            print(f"secondary ({arm}, amendment): {sec['verdict']} ({sec['n_partitions_pass']}/3)")
            out[f"gate_b_{arm}"] = sec
        sec = gate_b(records, stage="gain")
        print(f"secondary (gain stage of the primary arm): {sec['verdict']} ({sec['n_partitions_pass']}/3)")
        out["gate_b_gain_stage"] = sec
    return out


def summarize_sessions(records):
    group = [r for r in records if r["config"].get("setting") == "session"]
    if not group:
        return {}
    targets = sorted({r["config"]["target"] for r in group})
    arms = list(group[0]["metrics"]["arms"])
    print(f"\n## Sorted-unit sessions ({len(targets)} targets; frozen-decoder velocity R², rotation stage, "
          "seed mean per session)")
    print("| target | PCA refit ceiling | " + " | ".join(arms) + " |")
    print("|---|---|" + "---|" * len(arms))
    table = {}
    for t in targets:
        rows = [r for r in group if r["config"]["target"] == t]
        table[t] = {a: float(np.mean([_get(r["metrics"]["arms"], a, "stages", "rotation", "frozen_decoder",
                                           "velocity", "r2_mean") for r in rows])) for a in arms}
        ceiling = float(np.mean([r["metrics"]["reference"]["target_pca_refit_probe"]["velocity"]["r2_mean"]
                                 for r in rows]))
        print(f"| {t} | {ceiling:+.3f} | " + " | ".join(f"{table[t][a]:+.3f}" for a in arms) + " |")
    out = {"per_session": table}
    method_arms = [a for a in arms if a == "pretrained_M128" or a.startswith("pretrained_M128_top")]
    for arm in method_arms:
        for control in ("pretrained_M1", arm.replace("pretrained", "random")):
            gaps = np.array([table[t][arm] - table[t][control] for t in targets])
            n_pos = int((gaps > 0).sum())
            p = stats.binomtest(n_pos, len(gaps)).pvalue if len(gaps) else np.nan
            line = f"{arm} − {control}: {n_pos}/{len(gaps)} sessions positive (two-sided sign test p={p:.3f})"
            if len(gaps) >= 10:
                line += f", Wilcoxon p={stats.wilcoxon(gaps).pvalue:.3f}"
            print(line)
            out[f"{arm}_minus_{control}"] = {"gaps": gaps.tolist(), "n_positive": n_pos, "sign_test_p": p}
    return out


def summarize_basin180(records):
    if not records:
        return {}
    from basin_radius import RECOVERED_R2, SIDE_STARTS
    print(f"\n## Side test: 180° hypothesis ({len(records)} source models; orthogonal latent map)")
    print("| start | critic | recovered (direct R² ≥ 0.9) | converged to −z (negated R² ≥ 0.9) "
          "| median direct R² | median final max angle | n |\n|---|---|---|---|---|---|---|")
    rec = {}
    for start in [s[0] for s in SIDE_STARTS]:
        for critic in ("pretrained", "random"):
            rows = [x for r in records for x in r["metrics"]["latent_level"]
                    if x["start"] == start and x["critic"] == critic]
            if not rows:
                continue
            frac = float(np.mean([x["direct_r2_vs_identity"] >= RECOVERED_R2 for x in rows]))
            rec[(start, critic)] = frac
            print(f"| {start} | {critic} | {frac:.0%} | "
                  f"{np.mean([x['negated_r2'] >= RECOVERED_R2 for x in rows]):.0%} | "
                  f"{np.median([x['direct_r2_vs_identity'] for x in rows]):+.3f} | "
                  f"{np.median([x['final_max_angle_deg'] for x in rows]):.0f}° | {len(rows)} |")
        if start == "haar":
            for det in (1.0, -1.0):
                rows = [x for r in records for x in r["metrics"]["latent_level"]
                        if x["start"] == "haar" and x["critic"] == "pretrained" and x["initial_det"] == det]
                if rows:
                    print(f"| haar, det {det:+.0f} | pretrained | "
                          f"{np.mean([x['direct_r2_vs_identity'] >= RECOVERED_R2 for x in rows]):.0%} | "
                          f"{np.mean([x['negated_r2'] >= RECOVERED_R2 for x in rows]):.0%} | "
                          f"{np.median([x['direct_r2_vs_identity'] for x in rows]):+.3f} | "
                          f"{np.median([x['final_max_angle_deg'] for x in rows]):.0f}° | {len(rows)} |")
    needed = [("one_plane_150", "pretrained"), ("one_plane_165", "pretrained"), ("one_plane_180", "pretrained")]
    if all(k in rec for k in needed):
        supported = (rec[needed[1]] < 0.5 and rec[needed[2]] < 0.5 and rec[needed[0]] >= 0.9)
        verdict = "SUPPORTED" if supported else "NOT SUPPORTED"
    else:
        verdict = "INCOMPLETE"
    print(f"Side hypothesis (recovery < 50% at 165–180° and ≥ 90% at 150°, one plane): {verdict}")
    return {"recovery": {f"{s}|{c}": v for (s, c), v in rec.items()}, "verdict": verdict}


def summarize(results_dir):
    records = results.load_records(results_dir, EXPERIMENT) if (Path(results_dir) / EXPERIMENT).exists() else []
    basin = (results.load_records(results_dir, BASIN_EXPERIMENT)
             if (Path(results_dir) / BASIN_EXPERIMENT).exists() else [])
    if not records and not basin:
        print(f"No WS3 results under {results_dir}")
        return {}
    out = {}
    if records:
        out.update(summarize_alignment(records))
        out["sessions"] = summarize_sessions(records)
    out["basin180"] = summarize_basin180(basin)
    return out


# ---------------------------------------------------------------------------

def parser():
    p = argparse.ArgumentParser(description="WS3: critic-selected alignment without correspondence")
    sub = p.add_subparsers(dest="setting", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--ms", type=int, nargs="+", default=list(MS))
    common.add_argument("--top-k", type=int, default=4,
                        help="secondary arm: refine the k best starts, keep the best refined bound (0 disables)")
    common.add_argument("--steps", type=int, default=600, help="rotation refinement steps (Nov 9 basin test: 600)")
    common.add_argument("--lr", type=float, default=1e-2)
    common.add_argument("--gain-steps", type=int, default=300, help="per-feature gain stage (0 disables)")
    common.add_argument("--gain-lr", type=float, default=1e-2)
    common.add_argument("--score-batches", type=int, default=8,
                        help="windows per candidate score = score_batches x batch_size (same windows for all)")
    common.add_argument("--no-dca", action="store_true", help="debug only: skip DCA initialization")
    common.add_argument("--source-epochs", type=int, default=None,
                        help="debug only: override the benchmark's 10 source-training epochs")
    common.add_argument("--device", default="auto")
    common.add_argument("--out", default=str(REPO_ROOT / "results" / "nov23"))
    s = sub.add_parser("synthetic", parents=[common])
    s.add_argument("--n-samples", type=int, default=30000)
    s.add_argument("--n-units", type=int, default=30)
    s.add_argument("--noise-std", type=float, default=1.0)
    s.add_argument("--ydim", type=int, default=3)
    s.add_argument("--epochs", type=int, default=10)
    s = sub.add_parser("pseudo", parents=[common])
    s.add_argument("--overlap", type=float, default=0.0)
    s.add_argument("--partition-seed", type=int, default=0)
    s.add_argument("--data", default=None, help=f"default: the registry path of {SOURCE_SESSION}")
    s = sub.add_parser("session", parents=[common])
    s.add_argument("--source", default=SOURCE_SESSION)
    s.add_argument("--target", required=True)
    s = sub.add_parser("prepare", help="fill the registry cache for the session setting (run once)")
    s.add_argument("--source", default=SOURCE_SESSION)
    s.add_argument("--targets", nargs="+", default=None, help="default: the Nov 9 targets")
    s = sub.add_parser("summarize")
    s.add_argument("results_dir", nargs="?", default=str(REPO_ROOT / "results" / "nov23"))
    s.add_argument("--json", default=None, help="also write the summary dict here")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.setting == "prepare":
        if args.targets is None:
            from cpic.exp_utils.registry import session_roles
            args.targets = session_roles()["indy"]["nov9_targets"]
        prepare(args)
        return
    if args.setting == "summarize":
        out = summarize(args.results_dir)
        if args.json:
            import json
            Path(args.json).write_text(json.dumps(results.to_jsonable(out), indent=1))
        return
    run_cli(args)


if __name__ == "__main__":
    main()
