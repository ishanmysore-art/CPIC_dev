"""The one-time lockbox evaluation: guards, the freeze-amendment rules, and an end-to-end run on
FAKE sessions (never the real lockbox; CPU only)."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("lockbox_eval", REPO / "experiments" / "nov23" / "lockbox_eval.py")
lockbox_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lockbox_eval)


def fd(v):
    return {"frozen_pooled_decoder": {"velocity": {"r2_mean": v}, "position_restandardized": {"r2_mean": v}}}


def target(zs, rf, **arms):
    return {"zero_shot": fd(zs), "refine_pretrained": fd(rf), "few_shot": {}, **{a: fd(v) for a, v in arms.items()}}


def record(k, seed, targets, variant="standard", validity=None):
    metrics = {"targets": targets}
    if validity is not None:
        metrics["validity"] = validity
    return {"config": {"k": k, "subset": 0, "seed": seed, "variant": variant}, "metrics": metrics}


def valid(ratios):
    return {n: {"velocity_sd_ratio": r, "degenerate_test_segment": r < 0.5} for n, r in ratios.items()}


class GuardTests(unittest.TestCase):
    def test_refuses_without_env(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CPIC_LOCKBOX_UNLOCKED", None)
            with self.assertRaises(lockbox_eval.LockboxNotUnlocked):
                lockbox_eval.run_one(0, out_dir="unused", confirmed=True)

    def test_refuses_without_confirmation(self):
        with mock.patch.dict(os.environ, {"CPIC_LOCKBOX_UNLOCKED": "1"}):
            with self.assertRaises(lockbox_eval.LockboxNotUnlocked):
                lockbox_eval.run_one(0, out_dir="unused", confirmed=False)

    def test_never_trains_missing_model(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"CPIC_LOCKBOX_UNLOCKED": "1"}):
            with self.assertRaises(FileNotFoundError):
                lockbox_eval.run_one(0, out_dir=tmp, model_dir=tmp, confirmed=True)

    def test_lockbox_sessions_are_the_committed_draw(self):
        self.assertEqual(len(lockbox_eval.lockbox_sessions()), 9)


class SummaryTests(unittest.TestCase):
    def test_seed_means_gains_and_dev_comparison(self):
        box = [record("all", 0, {"a": target(0.10, 0.20), "b": target(0.30, 0.25)}),
               record("all", 1, {"a": target(0.20, 0.30), "b": target(0.30, 0.35)})]
        dev = [record("all", 0, {"d": target(0.2, 0.3)}), record("1", 0, {"d": target(0.0, 0.0)})]
        s = lockbox_eval.summarize_lockbox(box, dev)
        self.assertAlmostEqual(s["lockbox"]["zero_shot"]["a"], 0.15)
        self.assertAlmostEqual(s["lockbox"]["refinement_gain"]["a"], 0.10)
        self.assertAlmostEqual(s["lockbox"]["refinement_gain"]["b"], 0.0)
        self.assertEqual(s["lockbox"]["n_gain_positive"], 1)
        self.assertEqual(list(s["dev_k_all"]["zero_shot"]), ["d"], "only K=all standard dev runs")


class FreezeRuleTests(unittest.TestCase):
    sessions = [f"s{i}" for i in range(9)]

    def box(self, zs, rf, ratios=None, **linear):
        """Two seed records; linear arms only in the seed-0 record, as run_one writes them."""
        ratios = ratios or {n: 1.0 for n in self.sessions}
        recs = []
        for seed in (0, 1):
            targets = {}
            for i, n in enumerate(self.sessions):
                arms = {a: v[i] for a, v in linear.items()} if seed == 0 else {}
                targets[n] = target(zs[i], rf[i], refine_random=rf[i] - 0.1, refine_fresh=rf[i] - 0.1,
                                    refine_pretrained_shuffled=rf[i] + 0.1, **arms)
            recs.append(record("all", seed, targets, validity=valid(ratios)))
        return recs

    def test_rule_needs_ceil_three_quarters_of_valid_sessions(self):
        zs = [0.1] * 7 + [-0.1] * 2
        rules = lockbox_eval.freeze_rules(self.box(zs, [z + 0.05 for z in zs]))["velocity"]
        l1 = rules["L1_zero_shot_positive"]
        self.assertEqual((l1["valid_sessions"]["n_positive"], l1["valid_sessions"]["min_positive_required"]), (7, 7))
        self.assertTrue(l1["verdict"])
        self.assertTrue(rules["L2_refined_vs_zero_shot"]["verdict"])
        self.assertTrue(rules["L2_refined_vs_refine_random"]["verdict"])
        self.assertFalse(rules["L2_refined_vs_refine_pretrained_shuffled"]["verdict"])
        zs6 = [0.1] * 6 + [-0.1] * 3
        self.assertFalse(lockbox_eval.freeze_rules(self.box(zs6, zs6))["velocity"]["L1_zero_shot_positive"]["verdict"])

    def test_degenerate_session_is_left_out_and_reported(self):
        zs = [0.1] * 6 + [-0.1] * 2 + [-47.0]
        ratios = {n: (0.08 if n == "s8" else 1.0) for n in self.sessions}
        out = lockbox_eval.freeze_rules(self.box(zs, zs, ratios))
        l1 = out["velocity"]["L1_zero_shot_positive"]
        self.assertEqual(l1["excluded_degenerate"], ["s8"])
        self.assertEqual((l1["valid_sessions"]["n_positive"], l1["valid_sessions"]["n_sessions"],
                          l1["valid_sessions"]["min_positive_required"]), (6, 8, 6))
        self.assertTrue(l1["verdict"])
        self.assertEqual((l1["all_sessions"]["n_positive"], l1["all_sessions"]["n_sessions"]), (6, 9))
        self.assertTrue(out["degenerate"]["s8"])
        self.assertAlmostEqual(out["velocity_sd_ratio"]["s8"], 0.08)

    def test_linear_comparisons_use_cpic_zero_shot_minus_baseline(self):
        zs = [0.12] * 9
        rules = lockbox_eval.freeze_rules(self.box(zs, zs, pca_pooled=[0.10] * 9, raw_pooled=[0.13] * 9))["velocity"]
        self.assertTrue(rules["L3_cpic_vs_pca_pooled"]["verdict"])
        self.assertAlmostEqual(rules["L3_cpic_vs_pca_pooled"]["valid_sessions"]["mean_delta"], 0.02)
        self.assertFalse(rules["L3_cpic_vs_raw_pooled"]["verdict"])
        self.assertAlmostEqual(rules["L3_cpic_vs_raw_pooled"]["mean_baseline"], 0.13)


t2 = None


def ws2_helpers():
    global t2
    if t2 is None:
        spec2 = importlib.util.spec_from_file_location("t2_lockbox_helpers", REPO / "tests" / "test_ws2_scaling.py")
        t2 = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(t2)
    return t2


class EndToEndOnFakeSessionsTests(unittest.TestCase):
    """run_one with a tiny saved model on fake Sabes files whose names are NOT lockbox sessions."""

    def setUp(self):
        h = ws2_helpers()
        self.h = h
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "sabes").mkdir()
        self.split = h.FAKE_SPLIT
        self.box_names = list(self.split["evaluation"])
        real_box = set(lockbox_eval.lockbox_sessions())
        self.assertFalse(real_box & set(self.box_names + self.split["source_pool"]))
        h.write_fake_sessions(root / "sabes", self.split["evaluation"] + self.split["source_pool"])
        self.env = mock.patch.dict(os.environ, {"CPIC_SABES_DIR": str(root / "sabes"),
                                                "CPIC_CACHE_DIR": str(root / "cache"),
                                                "CPIC_LOCKBOX_UNLOCKED": "1"})
        self.env.start()
        self.boxes = mock.patch.object(lockbox_eval, "lockbox_sessions", lambda: self.box_names)
        self.boxes.start()
        self.out, self.models = root / "results", root / "models"
        self.kwargs = dict(out_dir=self.out, model_dir=self.models, device="cpu", cfg=self.h.TINY,
                           confirmed=True, split=self.split, prep=self.h.SMALL_PREP,
                           fewshot_minutes=(0.1, "full"))

    def tearDown(self):
        self.boxes.stop()
        self.env.stop()
        self.tmp.cleanup()
        self.h.multisession_models_reset()

    def save_model(self, seed):
        ws2 = lockbox_eval.ws2
        sources, _, _ = ws2.load_sessions(ws2.source_names(self.split, "all", 0), self.h.SMALL_PREP)
        meta = {"run_id": ws2.run_id("all", 0, seed), "sources": list(sources), "seed": seed,
                "variant": "standard", "max_steps": None, "use_dca": True, "cfg": dict(self.h.TINY)}
        path = self.models / ws2.EXPERIMENT / f"{ws2.run_id('all', 0, seed)}.pt"
        ws2.train_or_load([ws2.neural(s)["train"] for s in sources.values()], "cpu", seed, self.h.TINY,
                          False, "standard", None, path, meta)

    def test_seed0_scores_linear_arms_once_and_every_record_has_validity(self):
        from cpic.results import load_records
        for seed in (0, 1):
            self.save_model(seed)
            self.assertIsNotNone(lockbox_eval.run_one(seed, **self.kwargs))
        recs = {r["config"]["seed"]: r for r in load_records(self.out, lockbox_eval.EXPERIMENT)}
        self.assertEqual(recs[0]["config"]["linear_arms"], ["pca_pooled", "raw_pooled"])
        self.assertEqual(recs[1]["config"]["linear_arms"], [])
        for name in self.box_names:
            t0, t1 = recs[0]["metrics"]["targets"][name], recs[1]["metrics"]["targets"][name]
            for arm in ("pca_pooled", "raw_pooled"):
                self.assertTrue(np.isfinite(t0[arm]["frozen_pooled_decoder"]["velocity"]["r2_mean"]))
                self.assertNotIn(arm, t1)
            for rec in recs.values():
                v = rec["metrics"]["validity"][name]
                self.assertGreater(v["velocity_sd_ratio"], 0)
                self.assertEqual(v["degenerate_test_segment"], v["velocity_sd_ratio"] < 0.5)
        # Evaluated once: a rerun does nothing.
        self.assertIsNone(lockbox_eval.run_one(0, **self.kwargs))
        s = lockbox_eval.summarize(self.out)
        self.assertIn("L3_cpic_vs_raw_pooled", s["rules"]["velocity"])
        self.assertEqual(s["rules"]["velocity"]["L1_zero_shot_positive"]["all_sessions"]["n_sessions"],
                         len(self.box_names))

    def test_linear_arms_see_only_source_neural_train_data(self):
        import ws2c_linear_pooled as ws2c
        seen = []
        real = ws2c.build_representations

        def spy(X_train_list, *args, **kwargs):
            seen.append([np.array(x) for x in X_train_list])
            return real(X_train_list, *args, **kwargs)
        self.save_model(0)
        with mock.patch.object(ws2c, "build_representations", spy):
            lockbox_eval.run_one(0, **self.kwargs)
        ws2 = lockbox_eval.ws2
        self.assertEqual(len(seen), 1)
        for x, name in zip(seen[0], self.split["subsets"]["all"][0]):
            np.testing.assert_array_equal(x, ws2.get_session(name, self.h.SMALL_PREP)["X"]["train"])


if __name__ == "__main__":
    unittest.main()
