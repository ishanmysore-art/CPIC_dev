"""CPU tests for WS2 multi-session pretraining (cpic.multisession.fit_pooled, experiments/nov23/ws2_scaling.py)."""

import importlib.util
import inspect
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from cpic import multisession
from cpic.CPIC import CPIC
from cpic.exp_utils.registry import PrepConfig
from cpic.multisession import (BENCHMARK, fit_pooled, pooled_epoch_batches, session_window_counts,
                               steps_per_epoch)
from cpic.results import load_records

REPO = Path(__file__).resolve().parents[1]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ws2 = load_module(REPO / "experiments" / "nov23" / "ws2_scaling.py", "ws2_scaling")
infra = load_module(REPO / "tests" / "test_nov23_infra.py", "test_nov23_infra")  # fake Sabes writer

TINY = dict(BENCHMARK, ydim=2, T=2, hidden_dim=8, batch_size=16, epochs=2, n_init_dca=1)
SMALL_PREP = PrepConfig(gap=5, drift_window_s=2.0)


class FakeDCA:
    """Stands in for dca.DynamicalComponentsAnalysis; records what it was given."""
    calls = []

    def __init__(self, T, rng_or_seed=None):
        self.T = T

    def estimate_data_statistics(self, X):
        FakeDCA.calls.append(X)
        self.X = np.concatenate(X) if isinstance(X, list) else np.asarray(X)

    def fit_projection(self, d, n_init=1):
        _, _, Vt = np.linalg.svd(self.X - self.X.mean(axis=0), full_matrices=False)
        self.coef_ = Vt[:d].T


def fake_dca():
    return {"dca": types.SimpleNamespace(DynamicalComponentsAnalysis=FakeDCA)}


def tagged_sessions(lengths, n_cols=4, seed=0):
    """
    Synthetic sessions whose column 0 is 10 * (session index + 1) and column 1 is the bin index
    within the session, so every window shows which session and which bins it came from.
    """
    rng = np.random.default_rng(seed)
    out = []
    for s, n in enumerate(lengths):
        X = rng.normal(size=(n, n_cols)).astype(np.float32) * 0.1
        X[:, 0] = 10.0 * (s + 1)
        X[:, 1] = np.arange(n)
        out.append(X)
    return out


def run_with_spy(X_list, **kwargs):
    """fit_pooled, recording every (past, future) batch CPIC.forward sees during training."""
    batches, original = [], CPIC.forward

    def spy(model, past, future, *args, **kw):  # a plain function, so it binds as a method
        batches.append(torch.cat([past, future], dim=1).detach().cpu().numpy())
        return original(model, past, future, *args, **kw)

    with mock.patch.object(CPIC, "forward", spy):
        model, info = fit_pooled(X_list, "cpu", 0, TINY, use_dca=False, **kwargs)
    return batches, model, info


def batch_sessions(batch):
    """Session index of every window in a (B, 2T, n) batch, checking each window is one session."""
    tags = np.round(batch[:, :, 0] / 10.0).astype(int) - 1
    return tags


class BatchScheduleTests(unittest.TestCase):
    def test_single_session_batches_cover_each_session_and_interleave(self):
        n_windows = [100, 37, 64]
        batches = pooled_epoch_batches(n_windows, 16, np.random.default_rng(0))
        self.assertEqual(len(batches), steps_per_epoch(n_windows, 16))
        sessions = [int(b[0, 0]) for b in batches]
        for b in batches:
            self.assertEqual(b.shape, (16, 2))
            self.assertEqual(len(set(b[:, 0])), 1)                       # one session per batch
            self.assertTrue(np.all(b[:, 1] < n_windows[b[0, 0]]))       # valid window starts
            self.assertEqual(len(set(b[:, 1])), 16)                      # no repeated window
        self.assertEqual([sessions.count(s) for s in range(3)], [100 // 16, 37 // 16, 64 // 16])
        # Interleaved, not one session after another: some consecutive batches change session.
        runs = 1 + sum(a != b for a, b in zip(sessions, sessions[1:]))
        self.assertGreater(runs, 3)

    def test_mixed_batches_mix_sessions(self):
        n_windows = [200, 200, 200]
        batches = pooled_epoch_batches(n_windows, 32, np.random.default_rng(0), mixed_batches=True)
        self.assertEqual(len(batches), steps_per_epoch(n_windows, 32, mixed_batches=True))
        n_mixed = sum(len(set(b[:, 0])) > 1 for b in batches)
        self.assertEqual(n_mixed, len(batches))

    def test_schedule_is_seeded(self):
        a = pooled_epoch_batches([50, 70], 8, np.random.default_rng(3))
        b = pooled_epoch_batches([50, 70], 8, np.random.default_rng(3))
        self.assertTrue(all(np.array_equal(x, y) for x, y in zip(a, b)))


class FitPooledTests(unittest.TestCase):
    def setUp(self):
        self.X = tagged_sessions([120, 90, 150])
        self.n_windows = session_window_counts(self.X, TINY["T"])

    def test_batches_are_single_session_and_windows_never_cross_sessions(self):
        batches, _, info = run_with_spy(self.X)
        self.assertEqual(len(batches), info["total_steps"])
        for batch in batches:
            tags = batch_sessions(batch)
            self.assertTrue(np.all(tags == tags[0, 0]), "a batch mixed sessions")
            # Bin indices inside every window are consecutive: the window is one contiguous
            # stretch of one session, never spanning a session boundary.
            self.assertTrue(np.all(np.diff(batch[:, :, 1], axis=1) == 1))
            s = tags[0, 0]
            self.assertTrue(np.all(batch[:, :, 1] < len(self.X[s])))

    def test_ten_epochs_over_pooled_windows_and_step_count_recorded(self):
        _, _, info = run_with_spy(self.X)
        expected = TINY["epochs"] * sum(n // TINY["batch_size"] for n in self.n_windows)
        self.assertEqual(info["total_steps"], expected)
        self.assertEqual(info["steps_per_epoch"], expected // TINY["epochs"])
        self.assertEqual(info["epochs_run"], TINY["epochs"])
        self.assertEqual(sum(h["steps"] for h in info["history"]), expected)
        self.assertEqual(info["n_windows"], self.n_windows)

    def test_max_steps_is_respected_below_and_beyond_one_epoch(self):
        per_epoch = steps_per_epoch(self.n_windows, TINY["batch_size"])
        for max_steps in (3, per_epoch + 2):
            batches, _, info = run_with_spy(self.X, max_steps=max_steps)
            self.assertEqual(len(batches), max_steps)
            self.assertEqual(info["total_steps"], max_steps)
            self.assertEqual(info["max_steps"], max_steps)

    def test_mixed_mode_really_mixes_and_windows_stay_inside_sessions(self):
        batches, _, info = run_with_spy(self.X, mixed_batches=True)
        self.assertTrue(info["mixed_batches"])
        n_mixed = sum(len(np.unique(batch_sessions(b)[:, 0])) > 1 for b in batches)
        self.assertGreater(n_mixed, 0.9 * len(batches))
        for batch in batches:
            tags = batch_sessions(batch)
            self.assertTrue(np.all(tags == tags[:, :1]), "a window spans two sessions")
            self.assertTrue(np.all(np.diff(batch[:, :, 1], axis=1) == 1))

    def test_dca_init_on_list_and_critic_warmup_like_cpic_fit(self):
        FakeDCA.calls = []
        cfg = dict(TINY, epochs=4)
        with mock.patch.dict(sys.modules, fake_dca()):
            model, info = fit_pooled(self.X, "cpu", 0, cfg, use_dca=True)
        self.assertIsInstance(FakeDCA.calls[-1], list)               # DCA saw the session list
        self.assertEqual(len(FakeDCA.calls[-1]), 3)
        self.assertTrue(info["dca_init"])
        # CPIC.fit trains the critic alone for epochs e < epochs / 4 (here epoch 0 only).
        self.assertEqual(info["critic_warmup_steps"], info["steps_per_epoch"])
        with mock.patch.dict(sys.modules, fake_dca()):
            _, info_steps = fit_pooled(self.X, "cpu", 0, cfg, use_dca=True, max_steps=8)
        self.assertEqual(info_steps["critic_warmup_steps"], 2)        # same fraction of steps

    def test_warmup_trains_only_the_critic(self):
        # With epochs = 1, CPIC.fit's rule (epoch 0 < 1/4) makes the whole run critic-only:
        # the encoder must stay exactly at the DCA initialization while the critic moves.
        cfg = dict(TINY, epochs=1)
        with mock.patch.dict(sys.modules, fake_dca()):
            init = multisession.DCA_init(self.X, T=cfg["T"], d=cfg["ydim"], n_init=1)
            torch.manual_seed(0)
            untrained_critic = multisession.make_cpic(4, "cpu", cfg).critic.state_dict()
            model, info = fit_pooled(self.X, "cpu", 0, cfg, use_dca=True)
        self.assertEqual(info["critic_warmup_steps"], info["total_steps"])
        np.testing.assert_allclose(model.encoder._mean.weight.detach().numpy(), init.T, rtol=0, atol=1e-6)
        moved = [not torch.equal(a, b) for a, b in zip(untrained_critic.values(),
                                                        model.critic.state_dict().values())]
        self.assertTrue(any(moved))

    def test_seeded_and_reproducible(self):
        _, m1, i1 = run_with_spy(self.X)
        _, m2, i2 = run_with_spy(self.X)
        self.assertEqual(i1["history"], i2["history"])
        for a, b in zip(m1.state_dict().values(), m2.state_dict().values()):
            self.assertTrue(torch.equal(a, b))

    def test_short_session_rejected_for_single_session_batches(self):
        with self.assertRaises(ValueError):
            fit_pooled(tagged_sessions([120, 10]), "cpu", 0, TINY, use_dca=False)


class NoBehaviorInTrainingTests(unittest.TestCase):
    BEHAVIOR = re.compile(r"cursor|finger|velocity|kinematic|position|\[\"Y\"\]|\['Y'\]")

    def test_training_functions_never_reference_behavior(self):
        for fn in (multisession.fit_pooled, multisession.pooled_epoch_batches,
                   multisession.fit_readin, multisession.make_cpic, ws2.train_or_load, ws2.neural):
            source = inspect.getsource(fn)
            code = "\n".join(l for l in source.splitlines() if not l.strip().startswith("#"))
            code = re.sub(r'"""[\s\S]*?"""', "", code)                  # drop docstrings
            self.assertIsNone(self.BEHAVIOR.search(code), f"{fn.__name__} mentions behavior")


def write_fake_sessions(root, names, seed=0):
    """Fake Sabes files (4 M1 electrodes, one silent in some sessions) with distinct rates."""
    rng = np.random.default_rng(seed)
    for i, name in enumerate(names):
        rates = list(rng.uniform(3.0, 12.0, size=4))
        if i % 2:
            rates[2] = 0.0
        infra.write_fake_sabes(root / f"{name}.mat", rates=rates, seed=seed + i)


FAKE_SPLIT = {
    "seed": 0,
    "evaluation": ["indy_20990105_01", "indy_20990106_01"],
    "source_pool": ["indy_20990101_01", "indy_20990102_01", "indy_20990103_01"],
    "k_values": [1, 2, "all"],
    "subsets": {"1": [["indy_20990101_01"], ["indy_20990103_01"]],
                "2": [["indy_20990101_01", "indy_20990102_01"]],
                "all": [["indy_20990101_01", "indy_20990102_01", "indy_20990103_01"]]},
}


class EndToEndTests(unittest.TestCase):
    """ws2_scaling.run_one through the real registry on tiny fake Sabes files."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "sabes").mkdir()
        write_fake_sessions(root / "sabes", FAKE_SPLIT["evaluation"] + FAKE_SPLIT["source_pool"])
        self.env = mock.patch.dict(os.environ, {"CPIC_SABES_DIR": str(root / "sabes"),
                                                "CPIC_CACHE_DIR": str(root / "cache")})
        self.env.start()
        self.out, self.models = root / "results", root / "models"
        self.kwargs = dict(out_dir=self.out, model_dir=self.models, device="cpu", cfg=TINY,
                           use_dca=False, fewshot_minutes=(0.1, 5, "full"), split=FAKE_SPLIT,
                           prep=SMALL_PREP)

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()
        multisession_models_reset()

    def test_run_writes_record_saves_model_and_only_neural_data_reaches_training(self):
        seen = {"pooled": [], "readin": []}
        real_pooled, real_readin = ws2.fit_pooled, ws2.fit_readin

        def spy_pooled(X_list, *args, **kwargs):
            seen["pooled"].append([np.array(x) for x in X_list])
            return real_pooled(X_list, *args, **kwargs)

        def spy_readin(X_train, *args, **kwargs):
            seen["readin"].append(np.array(X_train))
            return real_readin(X_train, *args, **kwargs)

        with mock.patch.object(ws2, "fit_pooled", spy_pooled), mock.patch.object(ws2, "fit_readin", spy_readin):
            path = ws2.run_one(2, 0, 0, **self.kwargs)
        self.assertTrue(Path(path).exists())

        sessions = {n: ws2.get_session(n, SMALL_PREP) for n in FAKE_SPLIT["evaluation"] + FAKE_SPLIT["source_pool"]}
        neural_train = {n: s["X"]["train"] for n, s in sessions.items()}
        behavior = [np.asarray(s["Y"][split]["cursor_pos"]) for s in sessions.values() for split in ("train", "test")]
        # The pooled model saw exactly the sources' neural train arrays, nothing else.
        self.assertEqual(len(seen["pooled"]), 1)
        for x, name in zip(seen["pooled"][0], FAKE_SPLIT["subsets"]["2"][0]):
            np.testing.assert_array_equal(x, neural_train[name])
        # Every refinement saw an evaluation session's neural train array (or its shuffle).
        self.assertEqual(len(seen["readin"]), 4 * len(FAKE_SPLIT["evaluation"]))
        for x in seen["readin"]:
            self.assertEqual(x.shape[1], 4)
            self.assertTrue(any(x.shape == neural_train[n].shape and
                                np.allclose(np.sort(x, axis=0), np.sort(neural_train[n], axis=0))
                                for n in FAKE_SPLIT["evaluation"]))
            self.assertFalse(any(x.shape == b.shape for b in behavior))

        (record,) = load_records(self.out, ws2.EXPERIMENT)
        self.assertEqual(record["run_id"], "K2_sub0_seed0")
        self.assertTrue(record["config"]["factorized_critic"])
        self.assertTrue(record["config"]["single_session_batches"])
        self.assertEqual(set(record["metrics"]["targets"]), set(FAKE_SPLIT["evaluation"]))
        t = record["metrics"]["targets"]["indy_20990105_01"]
        for arm in ["zero_shot", *ws2.REFINE_ARMS]:
            self.assertIn("velocity", t[arm]["frozen_pooled_decoder"])
            self.assertTrue(np.isfinite(t[arm]["bound_pooled_critic_test"]))
        self.assertFalse(t["few_shot"]["5min"]["available"])
        self.assertEqual(t["few_shot"]["0.1min"]["n_labeled_bins"], 120)
        for rep in ws2.FEWSHOT_REPRESENTATIONS:
            self.assertIn("velocity", t["few_shot"]["full"][rep])
        self.assertTrue((self.models / ws2.EXPERIMENT / "K2_sub0_seed0.pt").exists())
        self.assertGreater(record["metrics"]["training"]["total_steps"], 0)

        # Rerun: the record exists, so nothing is trained or written.
        with mock.patch.object(ws2, "fit_pooled", side_effect=AssertionError("retrained")):
            self.assertIsNone(ws2.run_one(2, 0, 0, **self.kwargs))

    def test_saved_model_is_reused_when_the_record_is_missing(self):
        path = ws2.run_one(1, 0, 0, refine=False, **self.kwargs)
        Path(path).unlink()
        with mock.patch.object(ws2, "fit_pooled", side_effect=AssertionError("retrained")):
            ws2.run_one(1, 0, 0, refine=False, **self.kwargs)
        (record,) = load_records(self.out, ws2.EXPERIMENT)
        self.assertTrue(record["timings"]["reloaded"])

    def test_step_matched_uses_the_k1_step_count_and_mixed_records_its_mode(self):
        ws2.run_one(1, 1, 0, refine=False, **self.kwargs)
        ws2.run_one("all", 0, 0, "step_matched", 1, refine=False, **self.kwargs)
        ws2.run_one("all", 0, 0, "mixed", refine=False, **self.kwargs)
        records = {r["run_id"]: r for r in load_records(self.out, ws2.EXPERIMENT)}
        k1 = records["K1_sub1_seed0"]["metrics"]["training"]["total_steps"]
        step = records["Kall_sub0_seed0_stepmatched_K1sub1"]
        self.assertEqual(step["config"]["max_steps"], k1)
        self.assertEqual(step["metrics"]["training"]["total_steps"], k1)
        self.assertEqual(len(step["sessions"]["source"]), 3)
        mixed = records["Kall_sub0_seed0_mixed"]
        self.assertTrue(mixed["metrics"]["training"]["mixed_batches"])
        self.assertFalse(mixed["config"]["single_session_batches"])
        ids = mixed["metrics"]["session_identity_bounds"]
        self.assertIn("mixed_minus_single", ids)
        # The summarizer runs on real records (incomplete grid: no verdict) and does not write
        # into the records directory.
        summary = ws2.summarize(self.out, FAKE_SPLIT)
        self.assertIsNone(summary["primary"]["verdict"])
        self.assertIn("step_matched", summary["ablations"])
        self.assertEqual(len(load_records(self.out, ws2.EXPERIMENT)), 3)

    def test_invalid_variant_combinations_are_refused(self):
        with self.assertRaises(ValueError):
            ws2.run_one(2, 0, 0, "mixed", **self.kwargs)
        with self.assertRaises(ValueError):
            ws2.run_one("all", 0, 0, "step_matched", None, **self.kwargs)


def multisession_models_reset():
    from cpic.models import use_factorized_critic
    use_factorized_critic(False)  # do not leak the process-wide switch into other test files


def fabricated_records(values, variant="standard", extra_seeds=None):
    """
    Records shaped like ws2_scaling's, from values[(k, subset, seed)][session] = zero-shot R².
    Refined = zero-shot + 0.1 / (1 + rank of K) so the gain shrinks with K.
    """
    records = []
    for (k, subset, seed), by_session in values.items():
        targets = {}
        for s, v in by_session.items():
            gain = 0.1 / (1 + ["1", "2", "4", "8", "16", "all"].index(k))
            fd = lambda x: {"velocity": {"r2_mean": x}, "position_restandardized": {"r2_mean": x}}
            fs = {"available": True, **{rep: {"velocity": {"r2_mean": v}} for rep in ws2.FEWSHOT_REPRESENTATIONS}}
            targets[s] = {"zero_shot": {"frozen_pooled_decoder": fd(v), "bound_pooled_critic_test": v},
                          **{a: {"frozen_pooled_decoder": fd(v + gain)} for a in ws2.REFINE_ARMS},
                          "few_shot": {"0.5min": fs, "1min": fs, "2min": fs, "5min": fs, "full": fs}}
        records.append({"run_id": f"K{k}_sub{subset}_seed{seed}_{variant}",
                        "config": {"k": k, "subset": subset, "seed": seed, "variant": variant,
                                   "match_subset": subset if variant == "step_matched" else None},
                        "metrics": {"targets": targets,
                                    "training": {"final_train_I_predictive": 1.0},
                                    "session_identity_bounds": {"mixed_minus_single": 0.5}}})
    return records


class SummarizerTests(unittest.TestCase):
    split = ws2.load_split()
    sessions = split["evaluation"]
    ks = ["1", "2", "4", "8", "16", "all"]

    def grid(self, f):
        """values for every (K, subset, seed) from f(k_index, session_index, subset, seed)."""
        out = {}
        for ki, k in enumerate(self.ks):
            for subset in range(len(self.split["subsets"][k])):
                for seed in range(3):
                    out[(k, subset, seed)] = {s: f(ki, si, subset, seed) for si, s in enumerate(self.sessions)}
        return out

    def summary(self, records):
        return ws2.summarize_records(records, self.split, n_perm=2000)

    def test_increasing_with_k_in_every_session_is_supported(self):
        rng = np.random.default_rng(0)
        recs = fabricated_records(self.grid(lambda ki, si, sub, seed: 0.1 * si + 0.05 * ki + 0.01 * rng.normal()))
        s = self.summary(recs)
        p = s["primary"]
        self.assertTrue(p["complete"])
        self.assertGreater(p["spearman"]["rho"], 0.9)
        self.assertLess(p["spearman"]["p"], 0.01)
        self.assertEqual(p["n_positive"], 7)
        self.assertTrue(p["verdict"])
        self.assertLess(s["curves"]["refinement_gain_velocity"]["spearman"]["rho"], 0)

    def test_gap_criterion_fails_with_only_five_of_seven_positive(self):
        # Strongly increasing over K = 1..16 in all sessions, but in two sessions K=all drops
        # below K=1: rho stays clearly positive, the 6-of-7 rule fails.
        def f(ki, si, sub, seed):
            if self.ks[ki] == "all" and si < 2:
                return -1.0
            return 0.1 * ki
        p = self.summary(fabricated_records(self.grid(f)))["primary"]
        self.assertEqual(p["n_positive"], 5)
        self.assertGreater(p["spearman"]["rho"], 0)
        self.assertLess(p["spearman"]["p"], 0.05)
        self.assertFalse(p["verdict"])

    def test_no_trend_is_not_supported(self):
        rng = np.random.default_rng(1)
        p = self.summary(fabricated_records(self.grid(lambda ki, si, sub, seed: rng.normal())))["primary"]
        self.assertFalse(p["verdict"])

    def test_decreasing_trend_is_not_supported_even_if_significant(self):
        p = self.summary(fabricated_records(self.grid(lambda ki, si, sub, seed: -0.1 * ki)))["primary"]
        self.assertLess(p["spearman"]["rho"], 0)
        self.assertFalse(p["verdict"])

    def test_incomplete_grid_gives_no_verdict(self):
        values = self.grid(lambda ki, si, sub, seed: 0.1 * ki)
        values = {key: v for key, v in values.items() if key[0] != "16"}
        p = self.summary(fabricated_records(values))["primary"]
        self.assertIsNone(p["verdict"])
        self.assertFalse(p["complete"])

    def test_seeds_are_averaged_before_subsets(self):
        # Subset 0 has one seed at 0.0; subset 1 has three seeds at 1.0. Seeds first, then
        # subsets: (0 + 1) / 2 = 0.5, not the run-weighted 0.75.
        values = {("4", 0, 0): {"x": 0.0}, ("4", 1, 0): {"x": 1.0}, ("4", 1, 1): {"x": 1.0},
                  ("4", 1, 2): {"x": 1.0}}
        table = ws2.cell_means(fabricated_records(values), ws2.zero_shot_r2)
        self.assertAlmostEqual(table["4"]["x"], 0.5)

    def test_ablation_records_stay_out_of_the_primary(self):
        base = fabricated_records(self.grid(lambda ki, si, sub, seed: 0.1 * ki))
        step = fabricated_records({("all", m, seed): {s: 5.0 for s in self.sessions}
                                   for m in range(3) for seed in range(3)}, variant="step_matched")
        mixed = fabricated_records({("all", 0, seed): {s: -5.0 for s in self.sessions} for seed in range(3)},
                                   variant="mixed")
        s = self.summary(base + step + mixed)
        self.assertAlmostEqual(s["primary"]["all_minus_1"][self.sessions[0]], 0.5)
        self.assertAlmostEqual(s["ablations"]["step_matched"]["minus_K1"][self.sessions[0]], 5.0)
        self.assertAlmostEqual(s["ablations"]["mixed"]["mixed_minus_standard"][self.sessions[0]], -5.5)

    def test_blocked_permutation_null_is_calibrated_for_a_perfect_trend(self):
        # Perfect monotone trend in all 7 sessions: the smallest attainable p with 2000 draws.
        table = {k: {s: float(i) for s in self.sessions} for i, k in enumerate(self.ks)}
        t = ws2.blocked_spearman(table, self.ks, [1, 2, 4, 8, 16, 21], n_perm=2000)
        self.assertAlmostEqual(t["rho"], 1.0)
        self.assertAlmostEqual(t["p"], 1 / 2001)


class CommandTests(unittest.TestCase):
    def test_commands_small_k_first_and_complete(self):
        tiers = ws2.nersc_commands(ws2.load_split())
        self.assertEqual(list(tiers), ["ws2_scaling_small", "ws2_scaling_mid", "ws2_scaling_large"])
        self.assertEqual(len(tiers["ws2_scaling_small"]), 27)
        self.assertEqual(len(tiers["ws2_scaling_mid"]), 18)
        self.assertEqual(len(tiers["ws2_scaling_large"]), 3 + 3 + 9)
        self.assertIn("--k 1 ", tiers["ws2_scaling_small"][0])
        all_lines = sum(tiers.values(), [])
        self.assertEqual(len(set(all_lines)), len(all_lines))


if __name__ == "__main__":
    unittest.main()
