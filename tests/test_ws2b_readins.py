"""CPU tests for WS2b: per-session read-ins with a shared critic
(cpic.multisession.fit_pooled_per_session, experiments/nov23/ws2b_readins.py)."""

import importlib.util
import inspect
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from cpic import multisession
from cpic.CPIC import CPIC
from cpic.multisession import (fit_pooled, fit_pooled_per_session, mean_encoder_state,
                               session_window_counts)
from cpic.results import load_records

REPO = Path(__file__).resolve().parents[1]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


t2 = load_module(REPO / "tests" / "test_ws2_scaling.py", "test_ws2_scaling_helpers")
ws2b = load_module(REPO / "experiments" / "nov23" / "ws2b_readins.py", "ws2b_readins")
ws2 = ws2b.ws2
TINY, SMALL_PREP, FakeDCA, fake_dca = t2.TINY, t2.SMALL_PREP, t2.FakeDCA, t2.fake_dca
tagged_sessions, batch_sessions = t2.tagged_sessions, t2.batch_sessions


def mean_weights(encoders):
    return [e._mean.weight.detach().clone() for e in encoders]


def run_with_spy(X_list, cfg=TINY, use_dca=False):
    """
    fit_pooled_per_session, recording for every training forward: the batch, the read-in object
    and the critic object it went through, and every read-in's weights just before the step.
    """
    import copy as copy_module
    calls, original = [], CPIC.forward
    copies = []  # the read-ins are multisession's first K deep copies (of the initial encoder)

    def recording_deepcopy(x, *args):
        y = copy_module.deepcopy(x, *args)
        copies.append(y)
        return y

    def spy(model, past, future, *args, **kw):
        calls.append({"batch": torch.cat([past, future], dim=1).detach().cpu().numpy(),
                      "encoder": model.encoder, "critic": model.critic,
                      "weights": mean_weights(copies[:len(X_list)])})
        return original(model, past, future, *args, **kw)

    fake_copy = mock.Mock(deepcopy=recording_deepcopy)
    with mock.patch.object(CPIC, "forward", spy), mock.patch.object(multisession, "copy", fake_copy):
        if use_dca:
            with mock.patch.dict(sys.modules, fake_dca()):
                model, encoders, info = fit_pooled_per_session(X_list, "cpu", 0, cfg, use_dca=True)
        else:
            model, encoders, info = fit_pooled_per_session(X_list, "cpu", 0, cfg, use_dca=False)
    assert all(a is b for a, b in zip(copies[:len(X_list)], encoders))
    return calls, model, encoders, info


class FitPerSessionTests(unittest.TestCase):
    def setUp(self):
        self.X = tagged_sessions([120, 90, 150])

    def test_every_session_gets_its_own_readin(self):
        calls, model, encoders, info = run_with_spy(self.X)
        self.assertEqual(len(encoders), 3)
        # Distinct modules with distinct parameter storage.
        ptrs = {p.data_ptr() for e in encoders for p in e.parameters()}
        self.assertEqual(len(ptrs), sum(1 for e in encoders for _ in e.parameters()))
        # Every batch went through the read-in of the session it came from.
        for c in calls:
            tags = batch_sessions(c["batch"])
            self.assertTrue(np.all(tags == tags[0, 0]), "a batch mixed sessions")   # single-session
            self.assertIs(c["encoder"], encoders[int(tags[0, 0])])
        # Each read-in was used, it moved, and the three ended up different.
        used = {id(c["encoder"]) for c in calls}
        self.assertEqual(used, {id(e) for e in encoders})
        W = mean_weights(encoders)
        self.assertFalse(torch.equal(W[0], W[1]) or torch.equal(W[1], W[2]))
        self.assertTrue(all(d > 0 for d in info["readin_relative_change_from_init"]))
        self.assertEqual(info["steps_by_session"],
                         [TINY["epochs"] * (n // TINY["batch_size"])
                          for n in session_window_counts(self.X, TINY["T"])])
        self.assertTrue(info["per_session_readins"])
        self.assertFalse(info["mixed_batches"])

    def test_a_step_updates_only_the_batch_sessions_readin(self):
        calls, _, encoders, _ = run_with_spy(self.X)
        snapshots = [c["weights"] for c in calls] + [mean_weights(encoders)]
        for j, c in enumerate(calls):
            s = int(batch_sessions(c["batch"])[0, 0])
            changed = {i for i in range(3) if not torch.equal(snapshots[j][i], snapshots[j + 1][i])}
            self.assertEqual(changed, {s}, f"step {j}: read-ins {changed} moved on a session-{s} batch")

    def test_critic_is_shared_and_trained_on_every_session(self):
        calls, model, _, _ = run_with_spy(self.X)
        self.assertTrue(all(c["critic"] is model.critic for c in calls))
        # Parameters of the shared optimizer: one critic, K read-ins, nothing else.
        n_critic = sum(1 for m in model.modules() if m is model.critic)
        self.assertEqual(n_critic, 1)

    def test_shared_dca_init_and_critic_only_warmup(self):
        # epochs = 1 -> CPIC.fit's rule makes the whole run critic-only, so every read-in must
        # still sit exactly at the ONE shared DCA initialization (fit on the session list).
        cfg = dict(TINY, epochs=1)
        FakeDCA.calls = []
        with mock.patch.dict(sys.modules, fake_dca()):
            init = multisession.DCA_init(self.X, T=cfg["T"], d=cfg["ydim"], n_init=1)
        _, model, encoders, info = run_with_spy(self.X, cfg, use_dca=True)
        self.assertIsInstance(FakeDCA.calls[-1], list)
        self.assertEqual(len(FakeDCA.calls[-1]), 3)
        self.assertEqual(info["critic_warmup_steps"], info["total_steps"])
        for e in encoders:
            np.testing.assert_allclose(e._mean.weight.detach().numpy(), init.T, rtol=0, atol=1e-6)

    def test_readins_frozen_during_warmup_then_trained(self):
        cfg = dict(TINY, epochs=4)
        calls, _, encoders, info = run_with_spy(self.X, cfg, use_dca=True)
        warm = info["critic_warmup_steps"]
        self.assertGreater(warm, 0)
        snapshots = [c["weights"] for c in calls] + [mean_weights(encoders)]
        for j in range(warm):
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(snapshots[j], snapshots[j + 1])))
        self.assertFalse(all(torch.equal(a, b) for a, b in zip(snapshots[warm], snapshots[-1])))

    def test_same_batches_in_same_order_as_fit_pooled(self):
        calls, _, _, info_ii = run_with_spy(self.X)
        pooled_batches = t2.run_with_spy(self.X)[0]
        self.assertEqual(len(calls), len(pooled_batches))
        self.assertEqual(info_ii["total_steps"], len(pooled_batches))
        for c, b in zip(calls, pooled_batches):
            np.testing.assert_array_equal(c["batch"], b)

    def test_one_session_is_exactly_fit_pooled(self):
        X = tagged_sessions([150])
        for use_dca in (False, True):
            ctx = mock.patch.dict(sys.modules, fake_dca()) if use_dca else mock.patch.dict({})
            cfg = dict(TINY, epochs=4)
            with ctx:
                ref, info_ref = fit_pooled(X, "cpu", 0, cfg, use_dca=use_dca)
                model, encoders, info = fit_pooled_per_session(X, "cpu", 0, cfg, use_dca=use_dca)
            for key, value in ref.state_dict().items():
                self.assertTrue(torch.equal(value, model.state_dict()[key]), f"{key} (dca={use_dca})")
            for key, value in ref.encoder.state_dict().items():
                self.assertTrue(torch.equal(value, encoders[0].state_dict()[key]))
            self.assertEqual(info_ref["history"], info["history"])

    def test_returned_model_carries_the_mean_readin(self):
        _, model, encoders, info = run_with_spy(self.X)
        self.assertTrue(all(model.encoder is not e for e in encoders))
        expected = {k: torch.stack([e.state_dict()[k] for e in encoders]).mean(0)
                    for k in encoders[0].state_dict()}
        for k, v in model.encoder.state_dict().items():
            torch.testing.assert_close(v, expected[k], rtol=0, atol=0)
        self.assertEqual(info["model_encoder"], "mean_of_session_readins")
        self.assertEqual(set(mean_encoder_state(encoders)), set(expected))

    def test_short_session_rejected(self):
        with self.assertRaises(ValueError):
            fit_pooled_per_session(tagged_sessions([120, 10]), "cpu", 0, TINY, use_dca=False)

    def test_seeded_and_reproducible(self):
        _, m1, e1, i1 = run_with_spy(self.X)
        _, m2, e2, i2 = run_with_spy(self.X)
        self.assertEqual(i1["history"], i2["history"])
        for a, b in zip(list(m1.parameters()) + list(e1.parameters()),
                        list(m2.parameters()) + list(e2.parameters())):
            self.assertTrue(torch.equal(a, b))


class NoBehaviorInTrainingTests(unittest.TestCase):
    def test_training_and_adaptation_code_never_references_behavior(self):
        for fn in (multisession.fit_pooled_per_session, multisession.mean_encoder_state,
                   multisession.with_encoder, ws2b.train_or_load, ws2b.select_source_readin):
            source = inspect.getsource(fn)
            code = "\n".join(l for l in source.splitlines() if not l.strip().startswith("#"))
            code = re.sub(r'"""[\s\S]*?"""', "", code)
            self.assertIsNone(t2.NoBehaviorInTrainingTests.BEHAVIOR.search(code),
                              f"{fn.__name__} mentions behavior")


class EndToEndTests(unittest.TestCase):
    """ws2b_readins.run_one through the real registry on tiny fake Sabes files."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "sabes").mkdir()
        split = t2.FAKE_SPLIT
        t2.write_fake_sessions(root / "sabes", split["evaluation"] + split["source_pool"])
        self.env = mock.patch.dict(os.environ, {"CPIC_SABES_DIR": str(root / "sabes"),
                                                "CPIC_CACHE_DIR": str(root / "cache")})
        self.env.start()
        self.out, self.models = root / "results", root / "models"
        self.kwargs = dict(out_dir=self.out, model_dir=self.models, device="cpu", cfg=TINY,
                           use_dca=False, fewshot_minutes=(0.1, "full"), split=split,
                           prep=SMALL_PREP)

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()
        t2.multisession_models_reset()

    def test_run_writes_record_and_only_neural_data_reaches_training(self):
        split = t2.FAKE_SPLIT
        seen = {"fit": [], "readin": []}
        real_fit, real_readin = ws2b.fit_pooled_per_session, ws2.fit_readin

        def spy_fit(X_list, *args, **kwargs):
            seen["fit"].append([np.array(x) for x in X_list])
            return real_fit(X_list, *args, **kwargs)

        def spy_readin(X_train, *args, **kwargs):
            seen["readin"].append((np.array(X_train), kwargs.get("init_encoder_state")))
            return real_readin(X_train, *args, **kwargs)

        with mock.patch.object(ws2b, "fit_pooled_per_session", spy_fit), \
                mock.patch.object(ws2, "fit_readin", spy_readin):
            path = ws2b.run_one(2, 0, 0, **self.kwargs)
        self.assertTrue(Path(path).exists())

        sessions = {n: ws2.get_session(n, SMALL_PREP) for n in split["evaluation"] + split["source_pool"]}
        neural_train = {n: s["X"]["train"] for n, s in sessions.items()}
        behavior = [np.asarray(s["Y"][seg]["cursor_pos"]) for s in sessions.values() for seg in ("train", "test")]
        # Training saw exactly the sources' neural train arrays.
        (fit_args,) = seen["fit"]
        self.assertEqual(len(fit_args), 2)
        for x, name in zip(fit_args, split["subsets"]["2"][0]):
            np.testing.assert_array_equal(x, neural_train[name])
        # Every refinement saw an evaluation session's neural train array (or its shuffle),
        # starting from the mean read-in.
        saved = torch.load(self.models / ws2b.EXPERIMENT / "K2_sub0_seed0.pt", weights_only=False)
        self.assertEqual(len(saved["encoder_states"]), 2)
        mean_state = {k: torch.stack([s[k] for s in saved["encoder_states"]]).mean(0)
                      for k in saved["encoder_states"][0]}
        for k, v in mean_state.items():
            torch.testing.assert_close(saved["state_dict"][f"encoder.{k}"], v, rtol=0, atol=0)
        self.assertEqual(len(seen["readin"]), 4 * len(split["evaluation"]))
        for x, init in seen["readin"]:
            self.assertTrue(any(x.shape == neural_train[n].shape and
                                np.allclose(np.sort(x, axis=0), np.sort(neural_train[n], axis=0))
                                for n in split["evaluation"]))
            self.assertFalse(any(x.shape == b.shape for b in behavior))
            torch.testing.assert_close(init["_mean.weight"], mean_state["_mean.weight"], rtol=0, atol=0)

        (record,) = load_records(self.out, ws2b.EXPERIMENT)
        self.assertEqual(record["run_id"], "K2_sub0_seed0")
        c = record["config"]
        self.assertEqual(c["variant"], ws2b.VARIANT)
        self.assertTrue(c["per_session_readins"] and c["single_session_batches"] and c["factorized_critic"])
        self.assertEqual(c["heldout_readin"], "mean_of_source_readins")
        t = record["metrics"]["targets"][split["evaluation"][0]]
        for arm in ["zero_shot", *ws2.REFINE_ARMS, "selected_source_readin"]:
            self.assertIn("velocity", t[arm]["frozen_pooled_decoder"])
            self.assertTrue(np.isfinite(t[arm]["bound_pooled_critic_test"]))
        sel = t["selected_source_readin"]
        self.assertIn(sel["source"], split["subsets"]["2"][0])
        self.assertEqual(sel["source"], max(sel["train_bound_by_source"], key=sel["train_bound_by_source"].get))
        for m in record["metrics"]["sources"].values():
            for label in ("own_readin", "mean_readin"):
                self.assertIn("velocity", m[label]["frozen_pooled_decoder_test"])
        self.assertEqual(len(record["metrics"]["training"]["readin_relative_distance_to_mean"]), 2)

        # Rerun: the record exists, nothing is trained. Missing record: the saved model is reused.
        with mock.patch.object(ws2b, "fit_pooled_per_session", side_effect=AssertionError("retrained")):
            self.assertIsNone(ws2b.run_one(2, 0, 0, **self.kwargs))
            Path(path).unlink()
            ws2b.run_one(2, 0, 0, refine=False, **self.kwargs)
        (record,) = load_records(self.out, ws2b.EXPERIMENT)
        self.assertTrue(record["timings"]["reloaded"])

    def test_both_arms_end_to_end_then_summarize(self):
        ws2.run_one("all", 0, 0, refine=True, **self.kwargs)
        ws2b.run_one("all", 0, 0, **self.kwargs)
        summary = ws2b.summarize(self.out, t2.FAKE_SPLIT)
        p = summary["primary"]
        self.assertIsNone(p["verdict"])                # one seed of three: incomplete
        self.assertEqual(p["n_sessions"], 2)
        self.assertTrue((self.out / "ws2b_readins_summary.json").exists())
        diag = summary["diagnostics"]["all"]
        self.assertTrue(diag["steps_match_paired_ws2_run"])   # same recipe, same step count


def fabricated(values, variant, ks=("4", "all")):
    """Records from values[(k, subset, seed)][session] = refined velocity R² (others derived)."""
    records = []
    for (k, subset, seed), by_session in values.items():
        targets = {}
        for s, v in by_session.items():
            fd = lambda x: {"velocity": {"r2_mean": x}, "position_restandardized": {"r2_mean": x}}
            fs = {"available": True, **{rep: {"velocity": {"r2_mean": v}} for rep in ws2.FEWSHOT_REPRESENTATIONS}}
            targets[s] = {"zero_shot": {"frozen_pooled_decoder": fd(v - 0.01), "bound_pooled_critic_test": v},
                          "refine_pretrained": {"frozen_pooled_decoder": fd(v), "bound_pooled_critic_test": v},
                          **{a: {"frozen_pooled_decoder": fd(v - 0.05)} for a in
                             ("refine_random", "refine_fresh", "refine_pretrained_shuffled")},
                          "few_shot": {"0.5min": fs, "1min": fs, "2min": fs, "5min": fs, "full": fs}}
            if variant == ws2b.VARIANT:
                targets[s]["selected_source_readin"] = {"frozen_pooled_decoder": fd(v - 0.02),
                                                        "bound_pooled_critic_test": v}
        training = {"total_steps": 100, "final_train_I_predictive": 1.0,
                    "readin_relative_change_from_init": [0.1, 0.2],
                    "readin_relative_distance_to_mean": [0.05, 0.05]}
        records.append({"run_id": f"K{k}_sub{subset}_seed{seed}", "config": {
            "k": k, "subset": subset, "seed": seed, "variant": variant},
            "metrics": {"targets": targets, "training": training, "sources": {}}})
    return records


class SummarizerTests(unittest.TestCase):
    split = ws2.load_split()
    sessions = split["evaluation"]

    def grid(self, f, ks=("4", "all"), seeds=(0, 1, 2)):
        return {(k, sub, seed): {s: f(k, i, seed) for i, s in enumerate(self.sessions)}
                for k in ks for sub in range(len(self.split["subsets"][k])) for seed in seeds}

    def summary(self, delta, seeds_ii=(0, 1, 2)):
        """Arm (i) = 0.1 + 0.01 * session index; arm (ii) = arm (i) + delta(session index)."""
        base = lambda k, i, seed: 0.1 + 0.01 * i
        shared = fabricated(self.grid(base), "standard")
        per = fabricated(self.grid(lambda k, i, seed: base(k, i, seed) + delta(i), seeds=seeds_ii), ws2b.VARIANT)
        return ws2b.summarize_records(shared, per, self.split)

    def test_all_positive_is_per_session_better(self):
        p = self.summary(lambda i: 0.02)["primary"]
        self.assertTrue(p["complete"])
        self.assertEqual(p["n_positive"], 7)
        self.assertAlmostEqual(p["wilcoxon"]["p"], 2 / 128)
        self.assertAlmostEqual(p["sign_test_p"], 2 / 128)
        self.assertEqual(p["verdict"], "per_session_better")
        self.assertAlmostEqual(p["mean_delta"], 0.02)

    def test_all_negative_is_shared_better(self):
        self.assertEqual(self.summary(lambda i: -0.03)["primary"]["verdict"], "shared_better")

    def test_six_of_seven_depends_on_where_the_negative_ranks(self):
        # One negative with the smallest |Δ| (rank 1): W− = 1, exact p = 4/128 < 0.05.
        small = self.summary(lambda i: -0.001 if i == 0 else 0.01 * (i + 1))["primary"]
        self.assertEqual(small["n_positive"], 6)
        self.assertAlmostEqual(small["wilcoxon"]["p"], 4 / 128)
        self.assertEqual(small["verdict"], "per_session_better")
        # One negative with the largest |Δ| (rank 7): W− = 7, p > 0.05.
        large = self.summary(lambda i: -0.5 if i == 0 else 0.01 * (i + 1))["primary"]
        self.assertEqual(large["n_positive"], 6)
        self.assertGreater(large["wilcoxon"]["p"], 0.05)
        self.assertEqual(large["verdict"], "no_detectable_difference")

    def test_five_of_seven_is_never_enough(self):
        p = self.summary(lambda i: -0.001 if i < 2 else 0.1)["primary"]
        self.assertEqual(p["n_positive"], 5)
        self.assertEqual(p["verdict"], "no_detectable_difference")

    def test_missing_seed_gives_no_verdict_and_pairs_runs(self):
        p = self.summary(lambda i: 0.02, seeds_ii=(0, 1))["primary"]
        self.assertFalse(p["complete"])
        self.assertIsNone(p["verdict"])
        # Arm (i) cells use only the runs arm (ii) has, so Δ is exactly 0.02, not diluted.
        self.assertAlmostEqual(p["mean_delta"], 0.02)

    def test_seed_pairing_uses_only_matching_runs(self):
        shared = fabricated(self.grid(lambda k, i, seed: 1.0 if seed == 2 else 0.0), "standard")
        per = fabricated(self.grid(lambda k, i, seed: 0.1, seeds=(0, 1)), ws2b.VARIANT)
        p = ws2b.summarize_records(shared, per, self.split)["primary"]
        self.assertAlmostEqual(p["mean_delta"], 0.1)         # seed 2 of arm (i) left out

    def test_secondaries_and_within_arm_controls(self):
        s = self.summary(lambda i: 0.02)
        self.assertNotIn("refined_velocity", s["secondary"]["all"])     # it is the primary
        self.assertEqual(s["secondary"]["4"]["refined_velocity"]["label"], "per_session_better")
        self.assertEqual(s["secondary"]["all"]["zero_shot_velocity"]["n_positive"], 7)
        w = s["within_per_session"]["all"]
        self.assertEqual(w["refine_pretrained_minus_refine_random"]["n_positive"], 7)
        self.assertAlmostEqual(w["refine_pretrained_minus_zero_shot"]["mean_delta"], 0.01)
        self.assertAlmostEqual(w["selected_minus_mean_zero_shot"]["mean_delta"], -0.01)
        self.assertTrue(s["secondary"]["all"]["selected_source_readin_vs_shared_zero_shot"]["complete"])
        self.assertTrue(s["diagnostics"]["all"]["steps_match_paired_ws2_run"])

    def test_exact_wilcoxon_matches_scipy(self):
        from scipy.stats import wilcoxon
        rng = np.random.default_rng(0)
        for _ in range(20):
            d = rng.normal(0.3, 1.0, size=7)
            ours = ws2b.wilcoxon_exact(d)["p"]
            try:
                ref = wilcoxon(d, alternative="two-sided", method="exact").pvalue
            except TypeError:                                 # older scipy
                ref = wilcoxon(d, alternative="two-sided", mode="exact").pvalue
            self.assertAlmostEqual(ours, ref, places=10)


class CommandTests(unittest.TestCase):
    def test_commands_and_sbatch(self):
        lines = ws2b.nersc_commands(ws2.load_split())
        self.assertEqual(len(lines), 3 + 9)
        self.assertEqual(len(set(lines)), len(lines))
        self.assertTrue(all("--k all " in l for l in lines[:3]))
        self.assertTrue(all("--k 4 " in l for l in lines[3:]))
        committed = REPO / "scripts" / "nersc" / "ws2b_readins_commands.txt"
        self.assertEqual(ws2b_pack_read(committed), lines)
        sbatch = (REPO / "scripts" / "nersc" / "ws2b_readins.sbatch").read_text()
        self.assertIn("--cpus-per-task=32", sbatch)
        self.assertIn("--qos=shared", sbatch)
        for l in lines:
            self.assertIn(l, sbatch)
        self.assertNotIn("lockbox", sbatch.lower())


def ws2b_pack_read(path):
    return [l.strip() for l in path.read_text().splitlines() if l.strip() and not l.startswith("#")]


if __name__ == "__main__":
    unittest.main()
