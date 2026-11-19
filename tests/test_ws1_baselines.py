"""CPU tests for WS1 baselines (experiments/nov23/ws1_baselines.py) on tiny synthetic sessions."""

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from cpic.exp_utils import registry
from cpic.exp_utils.registry import PrepConfig
from cpic.exp_utils.sessions import SessionPreprocessor
from cpic.multisession import BENCHMARK
from cpic.results import load_records

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ws1_baselines", REPO / "experiments" / "nov23" / "ws1_baselines.py")
ws1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ws1)

TINY = dict(BENCHMARK, ydim=2, T=2, hidden_dim=8, batch_size=64, epochs=1, n_init_dca=1)
PREP = PrepConfig(gap=5, drift_window_s=2.0)
N_CHANNELS = 8


def fake_session(seed, name, n_bins=1600, silent=()):
    """Registry-shaped session built with the registry's own preprocessing (fixed coordinates)."""
    rng = np.random.default_rng(seed)
    latent = np.cumsum(rng.normal(size=(n_bins, 2)), axis=0) * 0.05
    mixing = np.random.default_rng(123).normal(size=(2, N_CHANNELS))  # shared tuning across days
    rates = rng.uniform(0.1, 0.6, size=N_CHANNELS) * np.exp(0.4 * np.tanh(latent @ mixing))
    rates[:, 0] = 0.001  # below 0.5 Hz in every session: never in the source-kept set
    counts = rng.poisson(rates)
    for c in silent:
        counts[:, c] = 0
    raw = {"counts": counts, "channel": np.arange(N_CHANNELS), "unit": -np.ones(N_CHANNELS, dtype=int),
           "chan_names": [f"M1 {i + 1:03d}" for i in range(N_CHANNELS)],
           "cursor_pos": 10 * latent + 5 * seed, "duration_s": n_bins * PREP.bin_width_s}
    session = registry.preprocess(raw, PREP)
    session.update({"name": name, "chan_names": raw["chan_names"], "cfg": PREP.key_dict()})
    return session


class FakeDCA:
    """Stands in for dca.DynamicalComponentsAnalysis: top principal directions."""

    def __init__(self, T, rng_or_seed=None):
        self.T = T

    def estimate_data_statistics(self, X):
        self.X = np.asarray(X)

    def fit_projection(self, d, n_init=1):
        _, _, Vt = np.linalg.svd(self.X - self.X.mean(axis=0), full_matrices=False)
        self.coef_ = Vt[:d].T


class FakeCEBRA:
    """Stands in for cebra.CEBRA: a seeded random projection onto the unit sphere."""

    def __init__(self, output_dimension, device, **kwargs):
        self.d, self.kwargs = output_dimension, kwargs

    def fit(self, X):
        self.W = np.random.default_rng(int(np.abs(X).sum()) % 2**32).normal(size=(X.shape[1], self.d))
        return self

    def transform(self, X):
        Z = X @ self.W
        return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)


def fake_modules():
    return {"dca": types.SimpleNamespace(DynamicalComponentsAnalysis=FakeDCA),
            "cebra": types.SimpleNamespace(CEBRA=FakeCEBRA, __version__="fake")}


class PreparePairTest(unittest.TestCase):
    def test_nov9_protocol(self):
        src = fake_session(0, "indy_20160627_01")
        tgt = fake_session(1, "indy_20160624_03", silent=(5,))
        data = ws1.prepare_pair(src, tgt)
        keep = data["keep"]
        self.assertFalse(keep[0], "the below-threshold electrode is excluded")
        self.assertEqual(data["n_electrodes"]["source_kept"], int(keep.sum()))
        self.assertEqual(data["n_electrodes"]["silent_in_target_train"], 1)
        silent_col = int(np.flatnonzero(np.flatnonzero(keep) == 5)[0])
        for s in ws1.SEGMENTS:
            self.assertEqual(data["X_tgt"][s].shape[1], keep.sum())
            np.testing.assert_array_equal(data["X_tgt"][s][:, silent_col], 0.0)
        np.testing.assert_allclose(data["X_tgt"]["train"].mean(axis=0), 0.0, atol=1e-5)

    def test_matches_run_pair_preprocessing(self):
        """Registry columns restricted afterwards == Nov 9 run_pair's pre_a / pre_b (keep=A's set)."""
        rng = np.random.default_rng(0)
        counts_a, counts_b = rng.poisson(0.3, size=(1600, 6)), rng.poisson(0.3, size=(1600, 6))
        counts_a[:, 1] = 0
        counts_b[:, 3] = 0
        sessions = []
        for k, counts in enumerate((counts_a, counts_b)):
            raw = {"counts": counts, "channel": np.arange(6), "unit": -np.ones(6, dtype=int),
                   "chan_names": [f"M1 {i + 1:03d}" for i in range(6)],
                   "cursor_pos": rng.normal(size=(1600, 2)), "duration_s": 80.0}
            s = registry.preprocess(raw, PREP)
            s.update({"name": f"s{k}", "chan_names": raw["chan_names"], "cfg": PREP.key_dict()})
            sessions.append(s)
        data = ws1.prepare_pair(*sessions)
        splits = sessions[0]["splits"]
        kw = dict(bin_width_s=PREP.bin_width_s, drift_window_s=PREP.drift_window_s)
        pre_a = SessionPreprocessor(min_rate_hz=0.5, **kw).fit(counts_a[splits.segment("train")])
        pre_b = SessionPreprocessor(min_rate_hz=None, **kw).fit(counts_b[splits.segment("train")], keep=pre_a.keep)
        np.testing.assert_array_equal(data["keep"], pre_a.keep)
        for s in ws1.SEGMENTS:
            np.testing.assert_allclose(data["X_src"][s], pre_a.transform(counts_a[splits.segment(s)]), atol=1e-6)
            np.testing.assert_allclose(data["X_tgt"][s], pre_b.transform(counts_b[splits.segment(s)]), atol=1e-6)

    def test_mismatched_channels_raise(self):
        src, tgt = fake_session(0, "a"), fake_session(1, "b")
        tgt["chan_names"] = list(reversed(tgt["chan_names"]))
        with self.assertRaises(ValueError):
            ws1.prepare_pair(src, tgt)


class RunTargetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = fake_session(0, "indy_20160627_01")
        self.tgt = fake_session(1, "indy_20160624_03", silent=(5,))

    def tearDown(self):
        self.tmp.cleanup()

    def test_every_arm_writes_one_record(self):
        with mock.patch.dict(sys.modules, fake_modules()):
            outcome = ws1.run_target(self.src, self.tgt, ws1.ARMS, "cpu", 0, self.tmp.name, TINY,
                                     use_dca=True, prep=PREP.key_dict())
        records = {r["config"]["arm"]: r for r in load_records(self.tmp.name, ws1.EXPERIMENT)}
        self.assertEqual(set(records), set(ws1.ARMS), outcome)
        for arm, r in records.items():
            self.assertEqual(r["run_id"], f"indy_20160627_01__indy_20160624_03__{arm}__seed0")
            self.assertEqual(r["sessions"], {"source": ["indy_20160627_01"], "target": ["indy_20160624_03"]})
            expected_variants = {"zero_shot"} if arm == "raw" else {"zero_shot", "refined"}
            self.assertEqual(set(r["metrics"]["variants"]), expected_variants)
            for v in r["metrics"]["variants"].values():
                frozen = v["frozen_source_decoder"]
                self.assertEqual(set(frozen), {"velocity", "position_restandardized", "position_raw"})
                self.assertEqual(set(frozen["velocity"]["r2_by_offset"]), {"5", "10", "15"})
                self.assertTrue(np.isfinite(frozen["velocity"]["r2_mean"]))
                self.assertIn("velocity", v["refit_probe"])
            self.assertEqual(r["metrics"]["n_electrodes"]["silent_in_target_train"], 1)
        kept = records["raw"]["metrics"]["n_electrodes"]["source_kept"]
        self.assertEqual(records["raw"]["metrics"]["variants"]["zero_shot"]["latent_dim"], kept)
        for arm in ("cpic", "cpc", "dca", "cebra", "pca", "fa"):
            self.assertEqual(records[arm]["metrics"]["variants"]["zero_shot"]["latent_dim"], TINY["ydim"])
        for arm in ("cpic", "cpc"):
            self.assertIn("bound_source_critic_test_mean_latent", records[arm]["metrics"]["variants"]["refined"])
        self.assertEqual(records["cpc"]["config"]["arm"], "cpc")
        self.assertGreaterEqual(records["fa"]["extra"]["n_stable"], TINY["ydim"])

        # A resubmitted command never overwrites: every arm is skipped.
        with mock.patch.dict(sys.modules, fake_modules()):
            again = ws1.run_target(self.src, self.tgt, ws1.ARMS, "cpu", 0, self.tmp.name, TINY)
        self.assertTrue(all(v == "exists" for v in again.values()))

    def test_cpc_is_cpic_with_beta_zero(self):
        seen = []
        real = ws1.fit_standard

        def spy(X, device, seed, cfg, **kw):
            seen.append(cfg["beta"])
            return real(X, device, seed, cfg, **kw)
        with mock.patch.object(ws1, "fit_standard", spy):
            ws1.run_target(self.src, self.tgt, ["cpic", "cpc"], "cpu", 0, self.tmp.name, TINY, use_dca=False)
        self.assertEqual(seen, [TINY["beta"], 0.0])

    def test_missing_optional_packages_skip_cleanly(self):
        with mock.patch.dict(sys.modules, {"dca": None, "cebra": None}):
            outcome = ws1.run_target(self.src, self.tgt, ["cpic", "dca", "cebra", "pca"], "cpu", 0,
                                     self.tmp.name, TINY, use_dca=True)
        for arm in ("cpic", "dca", "cebra"):
            self.assertTrue(outcome[arm].startswith("unavailable"), outcome[arm])
        self.assertEqual([r["config"]["arm"] for r in load_records(self.tmp.name, ws1.EXPERIMENT)], ["pca"])


class LinearAlgebraTest(unittest.TestCase):
    def test_fa_posterior_matches_sklearn(self):
        from sklearn.decomposition import FactorAnalysis
        X = np.random.default_rng(0).normal(size=(500, 6)) @ np.random.default_rng(1).normal(size=(6, 6))
        ours = ws1.fit_fa(X, 3, seed=0)
        theirs = FactorAnalysis(n_components=3, random_state=0).fit(X)
        np.testing.assert_allclose(ws1.fa_posterior(ours, X), theirs.transform(X), atol=1e-8)

    def test_fa_ignores_silent_electrodes(self):
        X = np.random.default_rng(0).normal(size=(500, 6))
        X[:, 2] = 0.0
        fa = ws1.fit_fa(X, 2, seed=0)
        self.assertFalse(fa["active"][2])
        np.testing.assert_array_equal(fa["L"][2], 0.0)
        self.assertTrue(np.all(np.isfinite(ws1.fa_posterior(fa, X))))

    def test_stabilizer_finds_stable_electrodes_and_rotation(self):
        rng = np.random.default_rng(0)
        p, d = 20, 3
        L_src = rng.normal(size=(p, d))
        R, _ = np.linalg.qr(rng.normal(size=(d, d)))
        L_tgt = L_src @ R.T                       # target latents rotated by R
        unstable = np.array([1, 4, 9, 15])
        L_tgt[unstable] += 3 * rng.normal(size=(len(unstable), d))
        stable, O = ws1.stabilizer_alignment(L_src, L_tgt, np.ones(p, bool), n_stable=10)
        self.assertEqual(len(stable), 10)
        self.assertFalse(set(stable) & set(unstable))
        np.testing.assert_allclose(O, R, atol=1e-8)  # L_tgt O = L_src on stable rows

    def test_procrustes_refinement_recovers_rotation(self):
        rng = np.random.default_rng(0)
        Z = {s: rng.normal(size=(300, 4)) for s in ws1.SEGMENTS}
        R, _ = np.linalg.qr(rng.normal(size=(4, 4)))
        rotated = {s: z @ R + 1.0 for s, z in Z.items()}
        back = ws1.procrustes_onto(rotated, Z)
        np.testing.assert_allclose(back["test"], Z["test"], atol=0.05)


def fake_record(target, arm, seed, zs, ref=None):
    def variant(r2):
        return {"frozen_source_decoder": {"velocity": {"r2_mean": r2},
                                          "position_restandardized": {"r2_mean": r2 / 2}}}
    variants = {"zero_shot": variant(zs)}
    if ref is not None:
        variants["refined"] = variant(ref)
    return {"config": {"arm": arm, "seed": seed}, "sessions": {"target": [target]},
            "metrics": {"variants": variants}}


class SummaryTest(unittest.TestCase):
    def test_decision_rule(self):
        self.assertIsNone(ws1.decision([0.1] * 9)["verdict"], "fewer than 10 sessions: no verdict")
        self.assertTrue(ws1.decision([0.1 + 0.01 * k for k in range(12)])["verdict"])
        mixed = ws1.decision([0.1] * 8 + [-0.1] * 4)  # 67% positive
        self.assertFalse(mixed["verdict"])
        ties = ws1.decision([0.0] * 3 + [0.2 + 0.01 * k for k in range(9)])  # ties are not positive
        self.assertEqual(ties["n_positive"], 9)
        self.assertTrue(ties["verdict"])  # 9/12 = 75% meets the threshold
        down = ws1.decision([-0.1 - 0.01 * k for k in range(12)])
        self.assertLess(down["wilcoxon_p"], 0.05)
        self.assertFalse(down["verdict"], "a significant negative gap is not support")

    def test_seed_means_then_gaps(self):
        recs = [fake_record("t0", "cpic", s, 0.5 + 0.1 * s, 0.6) for s in range(3)]
        recs += [fake_record("t0", "pca", s, 0.4, 0.4) for s in range(2)]
        summary = ws1.summarize_records(recs)
        self.assertAlmostEqual(summary["session_means"]["cpic"]["zero_shot"]["t0"], 0.6)
        self.assertAlmostEqual(summary["comparisons"]["primary"]["pca"]["gaps"]["t0"], 0.2)
        self.assertEqual(summary["incomplete_sessions"], {"pca": ["t0"]})

    def test_reference_conclusion(self):
        targets = [f"t{k:02d}" for k in range(12)]
        recs = []
        for k, t in enumerate(targets):
            for s in range(3):
                recs.append(fake_record(t, "cpic", s, 0.5, 0.55))
                recs.append(fake_record(t, "raw", s, 0.5 + (0.01 if k % 2 else -0.01)))
                recs.append(fake_record(t, "pca", s, 0.4 - 0.001 * k, 0.4))
                recs.append(fake_record(t, "fa", s, 0.6, 0.6))
        summary = ws1.summarize_records(recs)
        primary = summary["comparisons"]["primary"]
        self.assertFalse(primary["raw"]["verdict"])
        self.assertTrue(primary["pca"]["verdict"])
        self.assertFalse(primary["fa"]["verdict"])
        self.assertIn("pca", summary["reference_conclusion"])
        self.assertNotIn("raw", summary["comparisons"]["secondary_refined"])  # raw has no refinement
        self.assertIn("cpic_zero_shot_vs_fa_stabilizer", summary["comparisons"]["exploratory"])

        none = [r for r in recs if r["config"]["arm"] != "pca"]
        for r in recs:
            if r["config"]["arm"] == "pca":
                r = json.loads(json.dumps(r))
                r["metrics"]["variants"]["zero_shot"]["frozen_source_decoder"]["velocity"]["r2_mean"] = 0.9
                none.append(r)
        self.assertIn("electrode correspondence", ws1.summarize_records(none)["reference_conclusion"])

    def test_summarize_writes_json(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, fake_modules()):
            src, tgt = fake_session(0, "indy_20160627_01"), fake_session(1, "indy_20160624_03")
            ws1.run_target(src, tgt, ["cpic", "pca", "raw"], "cpu", 0, tmp, TINY, use_dca=False)
            summary = ws1.summarize(tmp)
            self.assertTrue((Path(tmp) / "ws1_baselines_summary.json").exists())
            self.assertIn("pca", summary["velocity"]["comparisons"]["primary"])


class CommandsTest(unittest.TestCase):
    def test_every_dev_target_times_three_seeds(self):
        roles = registry.session_roles()
        commands = ws1.nersc_commands()
        targets = [t for t in roles["indy"]["dev"] if t != ws1.DEFAULT_SOURCE]
        self.assertEqual(len(commands), 3 * len(targets))
        self.assertFalse(any(f"--target {ws1.DEFAULT_SOURCE} " in c for c in commands))
        for lockbox in roles["indy"]["lockbox"]:
            self.assertFalse(any(lockbox in c for c in commands))
        for t in targets:
            for s in ws1.SEEDS:
                self.assertIn(f"--target {t} --seed {s} ", "\n".join(commands) + " ")

    def test_committed_command_file_is_current(self):
        path = REPO / "scripts" / "nersc" / "ws1_baselines_commands.txt"
        lines = [l for l in path.read_text().splitlines() if l and not l.startswith("#")]
        self.assertEqual(lines, ws1.nersc_commands())


if __name__ == "__main__":
    unittest.main()
