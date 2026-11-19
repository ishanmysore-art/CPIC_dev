"""WS4 masking: evaluation masks, the training-dropout hook (parity with CPIC's own
neuron_dropout_p), and the pre-registered summary rule."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from cpic.multisession import fit_standard
from cpic.results import make_record, write_record, load_records

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ws4_masking", REPO / "experiments" / "nov23" / "ws4_masking.py")
ws4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ws4)

TINY = {"ydim": 2, "T": 2, "beta": 1e-3, "hidden_dim": 16, "batch_size": 32, "lr": 1e-3,
        "epochs": 2, "n_init_dca": 1}
GROUPS = np.repeat(np.arange(30), [1, 2, 3, 4] * 7 + [1, 2])     # 30 electrodes, 1-4 units each


def toy_data(n=400, d=6, seed=0):
    rng = np.random.default_rng(seed)
    z = np.cumsum(rng.normal(size=(n, 2)), axis=0)
    X = z @ rng.normal(size=(2, d)) + 0.5 * rng.normal(size=(n, d))
    return (X - X.mean(0)).astype(np.float32)


def state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


class MaskTests(unittest.TestCase):
    def test_iid_mask_exact_and_deterministic(self):
        for level in ws4.LEVELS + ws4.CURVE_LEVELS:
            keep = ws4.eval_mask(GROUPS, "iid", level, 3)
            self.assertEqual(int((~keep).sum()), int(round(level * len(GROUPS))))
            np.testing.assert_array_equal(keep, ws4.eval_mask(GROUPS, "iid", level, 3))
        self.assertFalse(np.array_equal(ws4.eval_mask(GROUPS, "iid", 0.25, 0), ws4.eval_mask(GROUPS, "iid", 0.25, 1)))
        self.assertTrue(ws4.eval_mask(GROUPS, "iid", 0.0, 0).all())

    def test_grouped_mask_drops_whole_electrodes(self):
        max_per = np.bincount(GROUPS).max()
        for level in ws4.LEVELS:
            for rep in range(ws4.N_MASKS):
                keep = ws4.eval_mask(GROUPS, "grouped", level, rep)
                target = int(round(level * len(GROUPS)))
                dropped = int((~keep).sum())
                self.assertGreaterEqual(dropped, target)
                self.assertLess(dropped - target, max_per)
                for e in np.unique(GROUPS):          # an electrode is either fully kept or fully dropped
                    self.assertEqual(len(set(keep[GROUPS == e])), 1)

    def test_evaluation_grid(self):
        masks = ws4.evaluation_masks(GROUPS)
        self.assertEqual(len(masks), 1 + 2 * 3 * ws4.N_MASKS + 2 * ws4.N_MASKS)
        self.assertEqual(masks[0][0], "clean")


class DropoutHookTests(unittest.TestCase):
    def test_no_dropout_matches_fit_standard(self):
        X = toy_data()
        a, _ = ws4.fit_cpic(X, "cpu", 3, cfg=TINY, use_dca=False)
        b = fit_standard(X, "cpu", 3, cfg=TINY, use_dca=False)
        for k, v in state(a).items():
            torch.testing.assert_close(v, state(b)[k], rtol=0, atol=0)

    def test_fixed_p_hook_reproduces_neuron_dropout_p(self):
        """The hook is CPIC's own mechanism: same masks, so bit-identical training."""
        X = toy_data()
        a, info = ws4.fit_cpic(X, "cpu", 5, cfg=TINY, use_dca=False, dropout=("iid", 0.3, 0.3))
        b, _ = ws4.fit_cpic(X, "cpu", 5, cfg=TINY, use_dca=False, neuron_dropout_p=0.3)
        for k, v in state(a).items():
            torch.testing.assert_close(v, state(b)[k], rtol=0, atol=0)
        self.assertEqual(info["dropout"]["n_batches"], TINY["epochs"] * int(np.ceil((len(X) - 2 * TINY["T"]) / TINY["batch_size"])))
        none, _ = ws4.fit_cpic(X, "cpu", 5, cfg=TINY, use_dca=False)
        self.assertFalse(torch.equal(state(none)["encoder._mean.weight"], state(a)["encoder._mean.weight"]))
        self.assertEqual(len(a._forward_pre_hooks), 0)            # hook removed after fit

    def test_uniform_p_and_grouping(self):
        X = toy_data(d=6)
        groups = np.array([10, 10, 10, 20, 30, 30])
        model, _ = ws4.fit_cpic(X, "cpu", 0, cfg=TINY, use_dca=False)
        hook = ws4.MinibatchDropout(model, groups, 0.0, 0.5, seed=1)
        past = torch.ones(4, TINY["T"], 6)
        for _ in range(200):
            masked, _ = hook._hook(model, (past, past))
            m = masked[0, 0].numpy()
            for g in np.unique(groups):
                self.assertEqual(len(set(m[groups == g])), 1)       # a group drops together
            self.assertTrue(torch.equal(masked, masked[:1, :1].expand_as(masked)))  # shared over batch/time
        p = np.asarray(hook.p_drawn)
        self.assertTrue((p >= 0).all() and (p <= 0.5).all() and p.std() > 0.05)
        self.assertAlmostEqual(float(np.mean(hook.kept_fraction)), 1 - p.mean(), delta=0.08)


def readout(v):
    return {t: {"r2_mean": v} for t in ws4.TARGETS}


def fake_record(name, arm, seed, value):
    evals = [{"kind": "clean", "level": 0.0, "rep": 0, "frozen": readout(0.5), "refit": readout(0.5), "bound": 2.0}]
    evals += [{"kind": "iid", "level": 0.25, "rep": r, "frozen": readout(value + 0.01 * r),
               "refit": readout(0.4), "bound": 1.5} for r in range(ws4.N_MASKS)]
    return make_record(ws4.EXPERIMENT, ws4.run_id(name, arm, seed),
                       {"arm": arm, "seed": seed, "dataset": ws4.dataset_of(name)},
                       {"evaluations": evals}, sessions={"session": [name]})


class SummaryTests(unittest.TestCase):
    def test_primary_rule(self):
        names = [f"sub-C_ses-CO-201601{d:02d}" for d in range(1, 13)]
        with tempfile.TemporaryDirectory() as out:
            for i, name in enumerate(names):
                for seed in ws4.SEEDS:
                    write_record(fake_record(name, "none", seed, 0.20), out)
                    gain = 0.05 if i < 11 else -0.01                 # 11/12 sessions improve
                    write_record(fake_record(name, "iid", seed, 0.20 + gain), out)
            records = load_records(out, ws4.EXPERIMENT)
        self.assertAlmostEqual(ws4.cell_value(records[0], "frozen", "velocity", "iid", 0.25),
                               records[0]["metrics"]["evaluations"][1]["frozen"]["velocity"]["r2_mean"] + 0.02)  # mean of reps 0..4
        summary = ws4.summarize_records(records)
        c = summary["comparisons"]["primary"]["iid_vs_none_frozen_vel_iid25"]["perich"]
        self.assertEqual((c["n_sessions"], c["n_positive"]), (12, 11))
        self.assertTrue(c["verdict"])
        self.assertTrue(summary["primary_verdicts"]["perich"])
        self.assertIsNone(summary["primary_verdicts"]["indy"])
        self.assertIn("SUPPORTED on Perich", summary["reading"])

    def test_dataset_of(self):
        self.assertEqual(ws4.dataset_of("indy_20160627_01"), "indy")
        self.assertEqual(ws4.dataset_of("loco_20170210_03"), "loco")
        self.assertEqual(ws4.dataset_of("sub-C_ses-CO-20131003"), "perich")

    def test_inclusion_rule(self):
        def fake(n, gaps=(), silent=None):
            info = {"clock_gaps_s": [list(g) for g in gaps]}
            if silent is not None:
                info["longest_silent_run_s"] = silent
            return {"X": {"train": np.zeros((10, n))}, "columns": {"channel": np.arange(n) // 2}, "raw_info": info}
        self.assertTrue(ws4.inclusion(fake(64))["included"])
        self.assertFalse(ws4.inclusion(fake(63))["included"])
        self.assertFalse(ws4.inclusion(fake(80, gaps=[(10.0, 12.5)]))["included"])
        self.assertTrue(ws4.inclusion(fake(80, gaps=[(10.0, 10.5)]))["included"])
        self.assertFalse(ws4.inclusion(fake(80, silent=599.0))["included"])
        self.assertTrue(ws4.inclusion({**fake(80), "raw_info": {}})["included"])   # Sabes: nothing reported

    def test_committed_forecast_obeys_rule(self):
        committed = ws4.committed_sessions()
        inc = committed["expected_included"]["perich"]
        self.assertEqual(len(inc), 21)
        for name, f in committed["forecast"].items():
            ok = f["units_train_0p5hz"] >= ws4.MIN_UNITS and f["longest_silent_run_s"] <= ws4.MAX_SILENT_RUN_S
            self.assertEqual(ok, name in inc, name)

    def test_lockbox_never_a_candidate(self):
        roles = ws4.session_roles()
        cands = ws4.candidates()
        self.assertFalse(set(roles["indy"]["lockbox"]) & set(sum(cands.values(), [])))
        self.assertTrue(all(n.startswith(("sub-C_ses-CO-", "sub-M_ses-CO-")) for n in cands["perich"]))


if __name__ == "__main__":
    unittest.main()
