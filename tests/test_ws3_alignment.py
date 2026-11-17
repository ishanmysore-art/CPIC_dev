"""WS3: critic-selected, rotation-refined read-ins for a population without correspondence."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import odeint
from sklearn.linear_model import LinearRegression
from torch import nn

from cpic import results
from cpic.identifiability import (
    apply_readin, canonical_readin, eigen_angles, haar_orthogonal, latent_color, oracle_rotation,
    pca_whiten, recover_linear_map, refine_readin, reflection, rotation_by_angle, rotation_distance,
    rotation_with_plane_angles, score_rotations, select_rotation, whitened_pca,
)
from cpic.multisession import BENCHMARK, make_cpic, random_critic_like

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "cross_session"))


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ws3 = load_module(REPO / "experiments" / "nov23" / "ws3_alignment.py", "ws3_alignment")
pack_runs = load_module(REPO / "scripts" / "nersc" / "pack_runs.py", "pack_runs")

# ---------------------------------------------------------------------------
# Toy problem with a known optimum: the Rössler attractor (no symmetry, unlike Lorenz) observed
# through a random linear mixing, and a critic that scores the true one-step dynamics.
# ---------------------------------------------------------------------------

D, T, N_UNITS, TAU = 3, 2, 10, 0.1


def rossler(n, dt=0.2, skip=500):
    f = lambda s, _t: (-s[1] - s[2], s[0] + 0.2 * s[1], 0.2 + s[2] * (s[0] - 5.7))
    Z = odeint(f, [1.0, 1.0, 0.0], np.arange(n + skip) * dt)[skip:]
    return (Z - Z.mean(axis=0)) / Z.std(axis=0)


def quadratic_features(z):
    i, j = np.triu_indices(z.shape[1])
    return np.concatenate([z, z[:, i] * z[:, j]], axis=1)


class DynamicsCritic(nn.Module):
    """f(past, future) = -||future_0 - F(past_last)||² / tau, F a quadratic one-step predictor."""

    def __init__(self, coef, intercept):
        super().__init__()
        self.F = nn.Linear(coef.shape[1], D)
        with torch.no_grad():
            self.F.weight.copy_(torch.as_tensor(coef, dtype=torch.float32))
            self.F.bias.copy_(torch.as_tensor(intercept, dtype=torch.float32))
        i, j = np.triu_indices(D)
        self.i, self.j = torch.as_tensor(i), torch.as_tensor(j)

    def forward(self, x, y):
        n = x.shape[0]
        last = x.view(n, T, D)[:, -1]
        pred = self.F(torch.cat([last, last[:, self.i] * last[:, self.j]], dim=1))
        return -((pred[:, None] - y.view(n, T, D)[None, :, 0]) ** 2).sum(-1) / TAU


def toy_problem(trial, z, critic):
    rng = np.random.default_rng(100 + trial)
    X = z @ rng.normal(size=(N_UNITS, D)).T + 0.05 * rng.normal(size=(len(z), N_UNITS))
    pca = whitened_pca(X, D)
    Y = pca_whiten(pca, X)
    color = latent_color(z)
    return {"X": X, "pca": pca, "Y": Y, "color": color, "Q_star": oracle_rotation(Y, z, color),
            "candidates": [haar_orthogonal(D, rng) for _ in range(128)],
            "critics": {"pretrained": critic, "random": random_critic_like(critic, trial)}}


FAST = dict(batch_size=256, seed=0)


def refine(critic, p, Q0, steps=150):
    return refine_readin(critic, p["X"], p["pca"], p["color"], Q0, T, "cpu", steps=steps, lr=2e-2, **FAST)["Q"]


class CanonicalReadinTests(unittest.TestCase):
    def test_every_rotation_matches_source_moments_exactly(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(500, 12)) @ rng.normal(size=(12, 12)) + 3.0
        Z_src = rng.normal(size=(500, 4)) @ rng.normal(size=(4, 4)) + np.arange(4)
        pca, color = whitened_pca(X, 4), latent_color(Z_src)
        np.testing.assert_allclose(np.cov(pca_whiten(pca, X), rowvar=False), np.eye(4), atol=1e-10)
        np.testing.assert_allclose(color["C"] @ color["C"].T, np.cov(Z_src, rowvar=False), atol=1e-10)
        for Q in (np.eye(4), haar_orthogonal(4, rng), reflection(4, rng)):
            Z = apply_readin(canonical_readin(pca, color, Q), X)
            np.testing.assert_allclose(Z.mean(axis=0), Z_src.mean(axis=0), atol=1e-10)
            np.testing.assert_allclose(np.cov(Z, rowvar=False), np.cov(Z_src, rowvar=False), atol=1e-8)

    def test_gain_scales_input_columns(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(300, 6))
        pca, color = whitened_pca(X, 3), latent_color(rng.normal(size=(300, 3)))
        Q, g = haar_orthogonal(3, rng), np.exp(rng.normal(size=6))
        a = apply_readin(canonical_readin(pca, color, Q, g), X)
        K = canonical_readin(pca, color, Q)["W"]
        np.testing.assert_allclose(a, ((X - pca["mean"]) * g) @ K.T + color["mean"], atol=1e-10)

    def test_oracle_rotation_recovers_a_planted_rotation(self):
        rng = np.random.default_rng(2)
        Z_src = rng.normal(size=(2000, 4)) @ rng.normal(size=(4, 4))
        color = latent_color(Z_src)
        W = (Z_src - color["mean"]) @ color["C_inv"].T  # whitened source latents
        Q_true = haar_orthogonal(4, rng)
        Y = W @ Q_true  # target scores: W = Y Q_true^T, i.e. w = Q_true y
        np.testing.assert_allclose(oracle_rotation(Y, Z_src, color), Q_true, atol=1e-8)


class RotationGeometryTests(unittest.TestCase):
    def test_eigen_angles_and_distance(self):
        rng = np.random.default_rng(3)
        G = rotation_by_angle(6, 40, rng)
        np.testing.assert_allclose(eigen_angles(G), 40.0, atol=1e-8)
        one = rotation_with_plane_angles(6, [165], rng)
        np.testing.assert_allclose(eigen_angles(one), [165, 165, 0, 0, 0, 0], atol=1e-6)
        self.assertTrue(rotation_distance(G, np.eye(6))["within"])
        far = rotation_distance(rotation_by_angle(6, 61, rng), np.eye(6))
        self.assertFalse(far["within"])
        refl = rotation_distance(reflection(6, rng), np.eye(6))
        self.assertFalse(refl["det_match"])
        self.assertFalse(refl["within"])
        self.assertAlmostEqual(refl["max_angle_deg"], 180.0, places=6)

    def test_rotation_by_angle_is_unchanged(self):
        """rotation_by_angle (Nov 9 basin test) must draw exactly as before the refactor."""
        a = rotation_by_angle(8, 30, np.random.default_rng(5))
        basis = haar_orthogonal(8, np.random.default_rng(5))
        c, s = np.cos(np.deg2rad(30)), np.sin(np.deg2rad(30))
        G = np.eye(8)
        for k in range(4):
            U = basis[:, 2 * k:2 * k + 2]
            G = (np.eye(8) - U @ U.T + U @ np.array([[c, -s], [s, c]]) @ U.T) @ G
        np.testing.assert_allclose(a, G, atol=1e-12)

    def test_haar_in_d32_is_never_within_60_degrees(self):
        """Why PREREG's literal selection accuracy is ~0 at d=32: no Haar draw is close in every plane."""
        rng = np.random.default_rng(6)
        worst = [eigen_angles(haar_orthogonal(32, rng))[0] for _ in range(300)]
        self.assertGreater(min(worst), 120.0)

    def test_select_rotation_uses_only_first_M(self):
        scores = np.array([0.1, 0.5, 0.9, 0.2])
        self.assertEqual(select_rotation(scores, 1), 0)
        self.assertEqual(select_rotation(scores, 2), 1)
        self.assertEqual(select_rotation(scores, 4), 2)
        with self.assertRaises(ValueError):
            select_rotation(scores, 5)


class ToyCriticSelectionTests(unittest.TestCase):
    """The critic as a selector, on a toy whose correct orientation is known."""

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.z = rossler(4000)
        fit = LinearRegression().fit(quadratic_features(cls.z[:-1]), cls.z[1:])
        cls.critic = DynamicsCritic(fit.coef_, fit.intercept_)
        cls.problems = [toy_problem(trial, cls.z, cls.critic) for trial in range(3)]
        cls.scores = [{name: score_rotations(c, p["Y"], p["color"], p["candidates"], T, "cpu",
                                             max_batches=4, **FAST)
                       for name, c in p["critics"].items()} for p in cls.problems]

    def test_only_the_pretrained_critic_singles_out_the_true_orientation(self):
        for p, s in zip(self.problems, self.scores):
            for name, special in (("pretrained", True), ("random", False)):
                oracle = score_rotations(p["critics"][name], p["Y"], p["color"], [p["Q_star"]], T, "cpu",
                                         max_batches=4, **FAST)[0]
                self.assertEqual(bool(oracle > s[name].max()), special, name)

    def test_large_M_selection_finds_the_correct_basin_and_random_critic_does_not(self):
        """
        Refine the 4 best-scoring of M=128 starts and keep the best refined bound (the WS3
        top-k arm): the pretrained critic ends at Q* every time, the random critic never.
        (Plain select-then-refine lands in the wrong determinant component in about half of
        such toys, because near-reflections of Q* are far more common among Haar draws than
        near-rotations; see experiments/nov23/ws3/DESIGN.md.)
        """
        for p, s in zip(self.problems, self.scores):
            for name, expect in (("pretrained", True), ("random", False)):
                critic = p["critics"][name]
                top = np.argsort(s[name])[::-1][:4]
                refined = [refine(critic, p, p["candidates"][i]) for i in top]
                post = score_rotations(critic, p["Y"], p["color"], refined, T, "cpu", max_batches=4, **FAST)
                final = rotation_distance(refined[int(np.argmax(post))], p["Q_star"])
                self.assertEqual(final["max_angle_deg"] < 10.0, expect, f"{name}: {final}")

    def test_refinement_preserves_determinant(self):
        p = self.problems[0]
        Q0 = reflection(D, np.random.default_rng(9)) @ p["Q_star"]
        Q = refine(self.critic, p, Q0, steps=50)
        np.testing.assert_allclose(Q @ Q.T, np.eye(D), atol=1e-6)
        self.assertAlmostEqual(np.linalg.det(Q), np.linalg.det(Q0), places=5)

    def test_rotation_refinement_from_inside_the_basin_reaches_the_optimum(self):
        p = self.problems[1]
        Q0 = rotation_with_plane_angles(D, [40], np.random.default_rng(4)) @ p["Q_star"]
        Q = refine(self.critic, p, Q0)
        self.assertLess(rotation_distance(Q, p["Q_star"])["max_angle_deg"], 10.0)
        Z = apply_readin(canonical_readin(p["pca"], p["color"], Q), p["X"])
        r2 = 1 - ((Z - self.z) ** 2).sum() / ((self.z - self.z.mean(axis=0)) ** 2).sum()
        self.assertGreater(r2, 0.95)

    def test_gain_stage_runs_and_leaves_rotation_fixed(self):
        p = self.problems[2]
        out = refine_readin(self.critic, p["X"], p["pca"], p["color"], p["Q_star"], T, "cpu", steps=0,
                            gain_steps=20, gain_lr=1e-2, **FAST)
        np.testing.assert_allclose(out["Q"], p["Q_star"], atol=1e-6)
        self.assertEqual(out["gain"].shape, (N_UNITS,))
        self.assertTrue(np.all(out["gain"] > 0))
        self.assertTrue(any(h["stage"] == "gain" for h in out["history"]))


class BasinSideTestHelpers(unittest.TestCase):
    def test_recover_linear_map_accepts_an_explicit_start(self):
        tiny = dict(BENCHMARK, ydim=4, T=2, hidden_dim=8, batch_size=64)
        model = make_cpic(6, "cpu", tiny)
        Z = np.cumsum(np.random.default_rng(0).normal(size=(400, 4)), axis=0).astype(np.float32) * 0.05
        G0 = rotation_with_plane_angles(4, [180], np.random.default_rng(1))
        rec = recover_linear_map(model, Z, Z, steps=1, batch_size=64, init_G=G0)
        self.assertEqual(rec["initial_det"], 1.0)
        self.assertAlmostEqual(rec["initial_max_angle_deg"], 180.0, places=4)
        with self.assertRaises(ValueError):
            recover_linear_map(model, Z, Z, steps=1, batch_size=64, init_G=G0, init_angle_deg=10)

    def test_side_starts(self):
        basin = load_module(REPO / "experiments" / "cross_session" / "basin_radius.py", "basin_radius")
        rng = np.random.default_rng(0)
        for label, kind, angle in basin.SIDE_STARTS:
            G = basin.side_start(kind, angle, 32, rng)
            np.testing.assert_allclose(G @ G.T, np.eye(32), atol=1e-10)
            if kind == "one_plane":
                np.testing.assert_allclose(eigen_angles(G)[:2], angle, atol=1e-5)
                self.assertLess(eigen_angles(G)[2], 1e-5)
            elif kind == "reflection":
                self.assertAlmostEqual(np.linalg.det(G), -1.0)
        np.testing.assert_allclose(basin.side_start("all_planes", 180, 32, rng), -np.eye(32), atol=1e-10)


# ---------------------------------------------------------------------------
# Decision rule and NERSC packaging
# ---------------------------------------------------------------------------

def fake_record(partition, seed, method_r2, random_r2, setting="pseudo", overlap=0.0):
    def arm(r2):
        stage = {"agreement": {"direct_r2": r2}, "frozen_decoder": {"velocity": {"r2_mean": 0.1}}}
        return {"stages": {"rotation": stage, "gain": stage}}
    metrics = {"arms": {"pretrained_M128": arm(method_r2), "random_M128": arm(random_r2),
                        "pretrained_M128_top4": arm(method_r2), "random_M128_top4": arm(random_r2)}}
    config = {"setting": setting, "overlap": overlap, "partition_seed": partition, "seed": seed}
    return results.make_record(ws3.EXPERIMENT, f"pseudo_ov{overlap:g}_p{partition}_s{seed}", config, metrics)


class GateBTests(unittest.TestCase):
    def records(self, method, random):
        return [fake_record(p, s, method[p][s], random[p][s]) for p in range(3) for s in range(3)]

    def test_supported_with_two_of_three_partitions(self):
        method = [[0.9, 0.85, 0.1], [0.82, 0.81, 0.9], [0.1, 0.2, 0.95]]  # medians 0.85, 0.82, 0.2
        random = [[0.1, 0.6, 0.2]] * 3                                    # medians 0.2
        out = ws3.gate_b(self.records(method, random))
        self.assertEqual(out["n_partitions_pass"], 2)
        self.assertEqual(out["verdict"], "SUPPORTED")

    def test_random_critic_reaching_half_fails_the_gate(self):
        method = [[0.9] * 3] * 3
        random = [[0.1] * 3, [0.1] * 3, [0.5, 0.6, 0.1]]  # partition 2 median 0.5: not below 0.5
        self.assertEqual(ws3.gate_b(self.records(method, random))["verdict"], "NOT SUPPORTED")

    def test_one_partition_is_not_enough_and_missing_partitions_are_incomplete(self):
        method = [[0.9] * 3, [0.79] * 3, [0.5] * 3]
        random = [[0.0] * 3] * 3
        self.assertEqual(ws3.gate_b(self.records(method, random))["verdict"], "NOT SUPPORTED")
        partial = [r for r in self.records(method, random) if r["config"]["partition_seed"] < 2]
        self.assertEqual(ws3.gate_b(partial)["verdict"], "INCOMPLETE")

    def test_other_overlaps_and_settings_are_ignored(self):
        records = self.records([[0.9] * 3] * 3, [[0.0] * 3] * 3)
        records.append(fake_record(0, 9, -1.0, 0.9, overlap=0.5))
        self.assertEqual(ws3.gate_b(records)["verdict"], "SUPPORTED")


class NerscPackagingTests(unittest.TestCase):
    commands = REPO / "experiments" / "nov23" / "ws3" / "commands.txt"
    sbatch = REPO / "scripts" / "nersc" / "ws3_alignment.sbatch"

    def test_commands_cover_the_preregistered_design(self):
        lines = pack_runs.read_commands(self.commands)
        pseudo = [l for l in lines if "ws3_alignment.py pseudo" in l]
        self.assertEqual(len(pseudo), 27)  # 3 overlaps x 3 partitions x 3 seeds
        for overlap in ("0", "0.5", "1"):
            self.assertEqual(sum(f"--overlap {overlap} " in l for l in pseudo), 9)
        self.assertEqual(sum("ws3_alignment.py synthetic" in l for l in lines), 3)
        sessions = [l for l in lines if "ws3_alignment.py session" in l]
        self.assertEqual(len(sessions), 24)  # 8 targets x 3 seeds
        roles = __import__("json").loads((REPO / "experiments" / "nov23" / "session_roles.json").read_text())
        lockbox = set(roles["indy"]["lockbox"])
        self.assertFalse(any(name in l for l in sessions for name in lockbox))
        self.assertEqual(sum("--side180" in l for l in lines), 3)
        for line in lines:  # neural-only: no behavior flags exist, and every run writes under one root
            self.assertIn("--out results/nov23", line)

    def test_committed_sbatch_is_the_packed_commands_file(self):
        header = self.sbatch.read_text().splitlines()[0:2]
        self.assertEqual(header[0], "#!/bin/bash")
        args = ["--name", "ws3-alignment", "--per-gpu", "4", "--time", "04:00:00"]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "job.sbatch"
            with open(out, "w") as f:
                stdout = sys.stdout
                sys.stdout = f
                try:
                    pack_runs.main([str(self.commands), *args])
                finally:
                    sys.stdout = stdout
            self.assertEqual(out.read_text(), self.sbatch.read_text())


if __name__ == "__main__":
    unittest.main()
