"""CPU tests for WS2c pooled linear controls (experiments/nov23/ws2c_linear_pooled.py)."""

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from cpic import multisession
from cpic.results import load_records

REPO = Path(__file__).resolve().parents[1]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


t2 = load_module(REPO / "tests" / "test_ws2_scaling.py", "t2_helpers")  # fake sessions, FakeDCA, records
ws2c = load_module(REPO / "experiments" / "nov23" / "ws2c_linear_pooled.py", "ws2c_linear_pooled")
ws2 = ws2c.ws2


def have_dca():
    try:
        import dca  # noqa: F401
        return True
    except ImportError:
        return False


class DCAMatchesWS2InitTests(unittest.TestCase):
    @unittest.skipUnless(have_dca(), "dca package not installed")
    def test_dca_projection_is_exactly_fit_pooleds_initialization(self):
        rng = np.random.default_rng(0)
        X_list = [rng.normal(size=(400, 6)).astype(np.float32) for _ in range(3)]
        cfg = dict(t2.TINY, ydim=2, n_init_dca=2, epochs=1)
        seen = []
        real = multisession.DCA_init

        def spy(*args, **kwargs):
            V = real(*args, **kwargs)
            seen.append(np.array(V))
            return V
        with mock.patch.object(multisession, "DCA_init", spy):
            multisession.fit_pooled(X_list, "cpu", 7, cfg, use_dca=True, max_steps=1)
        V = ws2c.dca_projection(X_list, 7, cfg)
        self.assertEqual(len(seen), 1)
        np.testing.assert_array_equal(V, seen[0].astype(np.float64))
        # A different seed gives a different projection, so the match above is not trivial.
        self.assertFalse(np.allclose(np.abs(ws2c.dca_projection(X_list, 8, cfg)), np.abs(V)))


class EndToEndTests(unittest.TestCase):
    """run_one through the real registry on tiny fake Sabes files, with a deterministic fake DCA."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "sabes").mkdir()
        split = t2.FAKE_SPLIT
        t2.write_fake_sessions(root / "sabes", split["evaluation"] + split["source_pool"])
        self.env = mock.patch.dict(os.environ, {"CPIC_SABES_DIR": str(root / "sabes"),
                                                "CPIC_CACHE_DIR": str(root / "cache")})
        self.env.start()
        self.dca = mock.patch.dict(sys.modules, t2.fake_dca())
        self.dca.start()
        self.out = root / "results"
        self.kwargs = dict(out_dir=self.out, cfg=dict(t2.TINY, ydim=2), split=split, prep=t2.SMALL_PREP)

    def tearDown(self):
        self.dca.stop()
        self.env.stop()
        self.tmp.cleanup()

    def test_record_has_every_arm_and_only_source_neural_data_fits_representations(self):
        seen = []
        real = ws2c.build_representations

        def spy(X_train_list, *args, **kwargs):
            seen.append([np.array(x) for x in X_train_list])
            return real(X_train_list, *args, **kwargs)
        with mock.patch.object(ws2c, "build_representations", spy):
            path = ws2c.run_one("2", 0, 0, **self.kwargs)
        self.assertTrue(Path(path).exists())
        split = t2.FAKE_SPLIT
        sessions = {n: ws2.get_session(n, t2.SMALL_PREP) for n in split["evaluation"] + split["source_pool"]}
        self.assertEqual(len(seen), 1)
        for x, name in zip(seen[0], split["subsets"]["2"][0]):
            np.testing.assert_array_equal(x, sessions[name]["X"]["train"])

        (record,) = load_records(self.out, ws2c.EXPERIMENT)
        self.assertEqual(record["run_id"], "K2_sub0_seed0")
        self.assertEqual(record["config"]["variant"], "standard")
        self.assertEqual(set(record["metrics"]["targets"]), set(split["evaluation"]))
        for t in record["metrics"]["targets"].values():
            self.assertEqual(set(t), set(ws2c.ARMS))
            for arm in ws2c.ARMS:
                for readout in ws2c.READOUTS:
                    self.assertTrue(np.isfinite(t[arm]["frozen_pooled_decoder"][readout]["r2_mean"]))
        # Rerun: the record exists, nothing is refit.
        with mock.patch.object(ws2c, "build_representations", side_effect=AssertionError("refit")):
            self.assertIsNone(ws2c.run_one("2", 0, 0, **self.kwargs))

    def test_pca_and_raw_are_deterministic_across_seeds(self):
        out = {}
        for seed in (0, 1):
            ws2c.run_one("all", 0, seed, **self.kwargs)
        for r in load_records(self.out, ws2c.EXPERIMENT):
            out[r["config"]["seed"]] = r["metrics"]["targets"]
        for s in t2.FAKE_SPLIT["evaluation"]:
            for arm in ("pca_pooled", "raw_pooled"):
                self.assertAlmostEqual(out[0][s][arm]["frozen_pooled_decoder"]["velocity"]["r2_mean"],
                                       out[1][s][arm]["frozen_pooled_decoder"]["velocity"]["r2_mean"], places=10)


def linear_records(values):
    """Records shaped like ws2c's from values[(k, subset, seed)][session] = R² for every arm."""
    recs = []
    for (k, subset, seed), by_session in values.items():
        fd = lambda x: {"frozen_pooled_decoder": {"velocity": {"r2_mean": x},
                                                  "position_restandardized": {"r2_mean": x}}}
        recs.append({"config": {"k": k, "subset": subset, "seed": seed, "variant": "standard"},
                     "metrics": {"targets": {s: {a: fd(v) for a in ws2c.ARMS} for s, v in by_session.items()}}})
    return recs


class SummaryTests(unittest.TestCase):
    split = ws2.load_split()
    sessions = split["evaluation"]
    ks = ["1", "2", "4", "8", "16", "all"]

    def grid(self, f):
        return {(k, sub, seed): {s: f(ki, si) for si, s in enumerate(self.sessions)}
                for ki, k in enumerate(self.ks) for sub in range(len(self.split["subsets"][k]))
                for seed in range(3)}

    def run_summary(self, cpic_f, lin_f):
        cpic = t2.fabricated_records(self.grid(cpic_f))
        lin = linear_records(self.grid(lin_f))
        return ws2c.summarize_records(cpic, lin, self.split, n_perm=500)

    def test_cpic_above_baseline_everywhere_is_supported(self):
        s = self.run_summary(lambda ki, si: 0.1 * ki + 0.01 * si + 0.05, lambda ki, si: 0.1 * ki + 0.01 * si)
        for arm in ws2c.ARMS:
            p = s["velocity"]["arms"][arm]["P1_k_all"]
            self.assertTrue(p["complete"])
            self.assertEqual(p["n_positive"], 7)
            self.assertTrue(p["verdict"])
            self.assertAlmostEqual(p["mean_delta"], 0.05)

    def test_five_of_seven_is_not_supported(self):
        s = self.run_summary(lambda ki, si: 0.1 * ki + (0.05 if si < 5 else -0.05), lambda ki, si: 0.1 * ki)
        p = s["velocity"]["arms"]["pca_pooled"]["P1_k_all"]
        self.assertEqual(p["n_positive"], 5)
        self.assertFalse(p["verdict"])

    def test_identical_curves_give_zero_delta_and_no_support(self):
        s = self.run_summary(lambda ki, si: 0.1 * ki + 0.01 * si, lambda ki, si: 0.1 * ki + 0.01 * si)
        arm = s["velocity"]["arms"]["dca_pooled"]
        self.assertEqual(arm["P1_k_all"]["n_positive"], 0)
        self.assertFalse(arm["P1_k_all"]["verdict"])
        self.assertGreater(arm["S1_curve"]["rho"], 0.9)  # the baseline's own curve rises with K

    def test_growing_advantage_shows_in_s2(self):
        s = self.run_summary(lambda ki, si: 0.1 * ki + 0.01 * si + 0.02 * ki, lambda ki, si: 0.1 * ki + 0.01 * si)
        self.assertGreater(s["velocity"]["arms"]["raw_pooled"]["S2_delta_vs_k"]["rho"], 0.9)

    def test_missing_k_all_cell_gives_no_verdict(self):
        cpic = t2.fabricated_records(self.grid(lambda ki, si: 0.1 * ki))
        lin = [r for r in linear_records(self.grid(lambda ki, si: 0.0)) if r["config"]["k"] != "all"]
        s = ws2c.summarize_records(cpic, lin, self.split, n_perm=200)
        self.assertIsNone(s["velocity"]["arms"]["pca_pooled"]["P1_k_all"]["verdict"])


class CommandTests(unittest.TestCase):
    def test_one_command_per_k_subset_seed(self):
        split = ws2.load_split()
        cmds = ws2c.nersc_commands(split)
        expected = sum(len(split["subsets"][k]) for k in split["subsets"]) * len(ws2c.SEEDS)
        self.assertEqual(len(cmds), expected)
        self.assertEqual(len(set(cmds)), len(cmds))
        self.assertTrue(all("--device" not in c for c in cmds))  # CPU only


if __name__ == "__main__":
    unittest.main()
