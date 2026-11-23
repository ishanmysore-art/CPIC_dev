"""The one-time lockbox evaluation: guards and summary arithmetic (no training, CPU only)."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("lockbox_eval", REPO / "experiments" / "nov23" / "lockbox_eval.py")
lockbox_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lockbox_eval)


def target(zs, rf):
    def fd(v):
        return {"frozen_pooled_decoder": {"velocity": {"r2_mean": v}}}
    return {"zero_shot": fd(zs), "refine_pretrained": fd(rf), "few_shot": {}}


def record(k, seed, targets, variant="standard"):
    return {"config": {"k": k, "subset": 0, "seed": seed, "variant": variant},
            "metrics": {"targets": targets}}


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


if __name__ == "__main__":
    unittest.main()
