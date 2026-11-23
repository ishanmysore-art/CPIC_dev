"""WS8 set encoder: invariance, variable N, train-only context, no behavior in training, gates."""

import copy
import importlib.util
import unittest
from pathlib import Path

import numpy as np
import torch

from cpic.evaluation import heldout_bounds
from cpic.exp_utils.sessions import SessionPreprocessor, chronological_splits, prepare_session
from cpic.multisession import BENCHMARK
from cpic.set_encoder import (N_CONTEXT, N_STATS, PopulationStatsEncoder, SetEncoder,
                              activity_lags, context_features, encode_tokens,
                              fit_pooled_set_model, make_set_cpic, population_statistics,
                              session_context, session_normalization, session_tokens,
                              with_context)

REPO = Path(__file__).resolve().parents[1]
TINY = dict(BENCHMARK, ydim=3, T=2, hidden_dim=8, batch_size=16, epochs=2)
TOL = 1e-5


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ws8 = load_module(REPO / "experiments" / "nov23" / "ws8_set_encoder.py", "ws8_set_encoder")


def tokens(rng, lead, n, n_context=N_CONTEXT):
    act = torch.as_tensor(rng.normal(size=(*lead, n, 1)), dtype=torch.float32)
    ctx = torch.as_tensor(rng.normal(size=(n, n_context)), dtype=torch.float32)
    return with_context(act, ctx)


def fake_session(rng, n_bins=600, n_units=12, name="fake", with_behavior=True):
    """A registry-shaped session built with the real splitter and train-only preprocessor."""
    rates = rng.uniform(0.05, 0.6, size=n_units)
    counts = rng.poisson(rates, size=(n_bins, n_units)).astype(np.float64)
    raw = {"counts": counts, "channel": np.arange(n_units), "unit": np.zeros(n_units, int)}
    if with_behavior:
        raw["cursor_pos"] = np.cumsum(rng.normal(size=(n_bins, 2)), axis=0)
    splits = chronological_splits(n_bins, gap=5)
    pre = SessionPreprocessor(bin_width_s=0.05, min_rate_hz=None, drift_window_s=2.0)
    session = prepare_session(raw, splits, pre)
    session.update({"name": name, "cfg": {"bin_width_s": 0.05}})
    return session, counts


class TestPermutationInvariance(unittest.TestCase):
    def assert_invariant(self, encoder, n=23):
        """Latents (means) and log-variances move by <= 1e-5 in float32, ~0 in float64."""
        rng = np.random.default_rng(0)
        x = tokens(rng, (128, 4), n)   # 512 bins, like a quarter of one training minibatch
        perm = torch.as_tensor(rng.permutation(n))

        def outputs(enc, t):
            with torch.no_grad():
                return enc.get_mean(t), enc.get_logvars(t)

        for mode in ("train", "eval"):
            # train: SessionNorm uses the call's own statistics; eval: fixed session statistics.
            encoder.train(mode == "train")
            encoder.norm.stats = (None if mode == "train" else
                                  (torch.zeros(encoder.norm.dim), torch.ones(encoder.norm.dim)))
            mean, logvar = outputs(encoder, x)
            mean_p, logvar_p = outputs(encoder, x[..., perm, :])
            self.assertEqual(tuple(mean.shape), (128, 4, 3))
            self.assertLessEqual(float((mean - mean_p).abs().max()), TOL, mode)
            self.assertLessEqual(float((logvar - logvar_p).abs().max()), TOL, mode)
            enc64 = copy.deepcopy(encoder).double()
            if enc64.norm.stats is not None:
                enc64.norm.stats = tuple(t.double() for t in enc64.norm.stats)
            m64, v64 = outputs(enc64, x.double())
            m64p, v64p = outputs(enc64, x.double()[..., perm, :])
            self.assertLessEqual(float((m64 - m64p).abs().max()), 1e-10, mode)
            self.assertLessEqual(float((v64 - v64p).abs().max()), 1e-10, mode)
        encoder.norm.stats = None
        # A non-trivial function: different activity gives different latents.
        encoder.train()
        other, _ = outputs(encoder, tokens(np.random.default_rng(1), (128, 4), n))
        self.assertGreater(float((outputs(encoder, x)[0] - other).abs().max()), 1e-3)

    def test_set_encoder_is_permutation_invariant(self):
        torch.manual_seed(0)
        self.assert_invariant(SetEncoder(ydim=3, context_mean=np.ones(N_CONTEXT),
                                         context_sd=2 * np.ones(N_CONTEXT)))

    def test_stats_baseline_is_permutation_invariant(self):
        torch.manual_seed(0)
        self.assert_invariant(PopulationStatsEncoder(ydim=3))

    def test_whole_segment_latents_invariant_to_unit_order(self):
        """Shuffle the session's columns AND its context rows together: same latents."""
        torch.manual_seed(0)
        rng = np.random.default_rng(2)
        X = rng.normal(size=(200, 17)).astype(np.float32)
        X_train = rng.normal(size=(300, 17)).astype(np.float32)
        context = rng.normal(size=(17, N_CONTEXT)).astype(np.float32)
        perm = rng.permutation(17)
        for encoder in (SetEncoder(ydim=3), PopulationStatsEncoder(ydim=3)):
            model = make_set_cpic(encoder, "cpu", TINY)
            with session_normalization(model, X_train, context):
                Z = encode_tokens(model, X, context)
            with session_normalization(model, X_train[:, perm], context[perm]):
                Z_p = encode_tokens(model, X[:, perm], context[perm])
            self.assertLessEqual(float(np.abs(Z - Z_p).max()), TOL)

    def test_eval_requires_train_split_session_statistics(self):
        torch.manual_seed(0)
        rng = np.random.default_rng(4)
        X_train = rng.normal(size=(300, 11)).astype(np.float32)
        context = rng.normal(size=(11, N_CONTEXT)).astype(np.float32)
        model = make_set_cpic(SetEncoder(ydim=3), "cpu", TINY)
        with self.assertRaises(RuntimeError):
            encode_tokens(model, X_train, context)
        # Inside the block, the train split is standardized exactly; the stats are then removed.
        with session_normalization(model, X_train, context):
            with torch.no_grad():
                p = model.encoder.norm(model.encoder.pooled(
                    with_context(torch.as_tensor(X_train)[:, :, None], context)))
        np.testing.assert_allclose(p.mean(0).numpy(), 0, atol=1e-4)
        np.testing.assert_allclose(p.std(0, unbiased=False).numpy(), 1, atol=1e-2)
        self.assertIsNone(model.encoder.norm.stats)

    def test_population_statistics_match_numpy(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(6, 9)).astype(np.float32)
        got = population_statistics(torch.as_tensor(x)[..., None]).numpy()
        expected = np.column_stack([
            x.mean(1), x.std(1), *np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9], axis=1),
            (x > 0).mean(1), np.array([(np.outer(r, r).sum() - (r ** 2).sum()) / (9 * 8) for r in x])])
        self.assertEqual(got.shape, (6, N_STATS))
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)


class TestVariableNeuronCount(unittest.TestCase):
    def test_encoders_accept_any_n(self):
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        for encoder in (SetEncoder(ydim=3), PopulationStatsEncoder(ydim=3)):
            for n in (2, 37, 181):
                mean, var = encoder(tokens(rng, (4, 2), n))
                self.assertEqual(tuple(mean.shape), (4, 2, 3))
                self.assertTrue(bool(torch.isfinite(mean).all() and (var > 0).all()))

    def test_pooled_training_across_sessions_with_different_n(self):
        from cpic.models import use_factorized_critic
        rng = np.random.default_rng(0)
        X_list = [rng.normal(size=(n_bins, n)).astype(np.float32) for n_bins, n in ((120, 9), (90, 21))]
        contexts = [rng.normal(size=(X.shape[1], N_CONTEXT)).astype(np.float32) for X in X_list]
        try:
            for arm in ("set", "stats"):
                model, info = fit_pooled_set_model(arm, X_list, contexts, "cpu", seed=0, cfg=TINY)
                self.assertEqual(info["n_units"], [9, 21])
                # 2 epochs x (7 + 5) single-session batches of 16 windows.
                self.assertEqual(info["total_steps"], TINY["epochs"] * (116 // 16 + 86 // 16))
                self.assertTrue(np.isfinite(info["history"][-1]["loss"]))
                # The frozen model runs CPIC's own held-out bound on a token array.
                with session_normalization(model, X_list[1], contexts[1]):
                    bounds = heldout_bounds(model, session_tokens(X_list[1], contexts[1]).numpy(),
                                            batch_size=16, seed=0)
                self.assertTrue(np.isfinite(bounds["I_predictive_mean"]))
        finally:
            use_factorized_critic(False)

    def test_activity_lags_alignment(self):
        X = np.arange(12, dtype=np.float32).reshape(6, 2)
        A = activity_lags(X, history=2)
        self.assertEqual(A.shape, (6, 2, 3))
        np.testing.assert_array_equal(A[..., -1], X)          # current bin last
        np.testing.assert_array_equal(A[3, :, 0], X[1])      # two bins back
        np.testing.assert_array_equal(A[0, :, :2], 0)        # no past before the segment start


class TestContextFeatures(unittest.TestCase):
    def test_context_uses_train_split_only(self):
        rng = np.random.default_rng(0)
        session, counts = fake_session(rng)
        context = session_context(session, counts)
        self.assertEqual(context.shape, (12, N_CONTEXT))
        self.assertTrue(np.isfinite(context).all())

        # Rewrite every non-train bin (and the val/test arrays): nothing changes.
        changed = counts.copy()
        train = session["splits"].segment("train")
        mask = np.ones(len(counts), bool)
        mask[train] = False
        changed[mask] = rng.poisson(5.0, size=changed[mask].shape)
        session_changed = dict(session, X={**session["X"], "val": session["X"]["val"] * 0 + 9,
                                           "test": session["X"]["test"] * 0 - 9})
        np.testing.assert_array_equal(session_context(session_changed, changed), context)

        # Changing a train bin does change it (and the preprocessing check catches the mismatch).
        changed_train = counts.copy()
        changed_train[train.start + 3] += 4
        with self.assertRaises(ValueError):
            session_context(session, changed_train)
        other = context_features(changed_train[train], session["X"]["train"], 0.05)
        self.assertFalse(np.allclose(other, context))

    def test_context_values(self):
        rng = np.random.default_rng(1)
        counts = rng.poisson(0.5, size=(4000, 3)).astype(float)
        X = np.sqrt(counts) - np.sqrt(counts).mean(0)
        c = context_features(counts, X, 0.05)
        np.testing.assert_allclose(c[:, 0], np.log10(counts.mean(0) / 0.05), rtol=1e-5)
        np.testing.assert_allclose(c[:, -1], 0.0, atol=0.05)       # Poisson: Fano ~ 1
        np.testing.assert_allclose(c[:, 1:6], 0.0, atol=0.05)      # iid: no autocorrelation


class TestNoBehaviorInTraining(unittest.TestCase):
    def tearDown(self):
        from cpic.models import use_factorized_critic
        use_factorized_critic(False)

    def test_training_never_reads_behavior(self):
        rng = np.random.default_rng(0)
        sessions = {f"s{i}": fake_session(rng, n_bins=400, n_units=8 + 3 * i, name=f"s{i}")[0]
                    for i in range(2)}
        contexts = {n: rng.normal(size=(s["X"]["train"].shape[1], N_CONTEXT)).astype(np.float32)
                    for n, s in sessions.items()}
        # Same neural data, behavior removed entirely (any read would raise KeyError) ...
        no_behavior = {n: {k: v for k, v in s.items() if k != "Y"} for n, s in sessions.items()}
        # ... or replaced by garbage.
        garbage = {n: dict(s, Y={sp: {"cursor_pos": np.full_like(y["cursor_pos"], np.nan)}
                                 for sp, y in s["Y"].items()}) for n, s in sessions.items()}
        for arm in ("set", "stats"):
            states = []
            for variant in (sessions, no_behavior, garbage):
                model, _ = ws8.train_model(arm, 0, variant, contexts, "cpu", cfg=TINY, max_steps=5,
                                           verbose=False)
                states.append(model.state_dict())
            for other in states[1:]:
                for key in states[0]:
                    self.assertTrue(torch.equal(states[0][key], other[key]), f"{arm}: {key} differs")


class TestGates(unittest.TestCase):
    """The amendment's decision rule on fabricated records."""

    def record(self, arm, seed, set_name, values, adapter=None):
        sessions = {}
        for s, (i_pred, refit) in values.items():
            m = {"model": {"bound_test": i_pred, "refit_probe": {"velocity": {"r2_mean": refit}},
                           "frozen_pooled_decoder": {"velocity": {"r2_mean": refit}}}}
            if adapter is not None:
                m["adapter"] = {"bound_test": adapter[s], "refit_probe": {"velocity": {"r2_mean": 0.0}}}
            sessions[s] = m
        return {"config": {"arm": arm, "seed": seed, "set": set_name}, "metrics": {"sessions": sessions}}

    def records(self, set_gain, adapter_gap):
        within = [f"w{i}" for i in range(21)]
        unseen = {"indy": [f"i{i}" for i in range(7)], "loco": [f"l{i}" for i in range(10)],
                  "perich": [f"p{i}" for i in range(21)]}
        rng = np.random.default_rng(0)
        out = []
        for seed in (0, 1, 2):
            base = {s: (1.0 + rng.normal(0, 0.01), 0.1 + rng.normal(0, 0.01)) for s in within}
            out.append(self.record("stats", seed, "within", base))
            out.append(self.record("set", seed, "within",
                                   {s: (v[0] + set_gain, v[1] + set_gain) for s, v in base.items()}))
            for name, sess in unseen.items():
                vals = {s: (1.0, 0.1) for s in sess}
                out.append(self.record("stats", seed, name, vals))
                out.append(self.record("set", seed, name, vals,
                                       adapter={s: 1.0 - adapter_gap for s in sess}))
        return out

    def cost(self, r_c):
        return [{"metrics": {"r_c": r_c, "gate_c_pass": r_c <= 3.0, "device_name": "fake",
                             "per_arm": {}}}]

    def test_all_pass(self):
        s = ws8.summarize_records(self.records(0.05, 0.1), cost_records=self.cost(2.0))
        self.assertTrue(s["gate_a"]["pass"])
        self.assertTrue(s["gate_b"]["indy"]["pass"])
        self.assertEqual(s["verdict"], "WORTH PURSUING")

    def test_a_fails_first(self):
        s = ws8.summarize_records(self.records(0.0, 0.1), cost_records=self.cost(2.0))
        self.assertFalse(s["gate_a"]["pass"])
        self.assertEqual(s["verdict"], "NOT WORTH PURSUING: (a) failed")

    def test_b_and_c(self):
        s = ws8.summarize_records(self.records(0.05, -0.1), cost_records=self.cost(2.0))
        self.assertEqual(s["verdict"], "NOT WORTH PURSUING: (b) failed")
        s = ws8.summarize_records(self.records(0.05, 0.1), cost_records=self.cost(3.5))
        self.assertEqual(s["verdict"], "NOT WORTH PURSUING: (c) failed")

    def test_incomplete_without_cost_or_seeds(self):
        self.assertEqual(ws8.summarize_records(self.records(0.05, 0.1))["verdict"], "INCOMPLETE")
        recs = [r for r in self.records(0.05, 0.1) if r["config"]["seed"] != 2]
        self.assertEqual(ws8.summarize_records(recs, cost_records=self.cost(2.0))["verdict"], "INCOMPLETE")

    def test_session_sets_and_commands(self):
        sets = ws8.session_sets()
        self.assertEqual({k: len(v) for k, v in sets.items()},
                         {"within": 21, "indy": 7, "loco": 10, "perich": 21})
        self.assertFalse(set(sets["within"]) & set(sets["indy"]))
        cmds = ws8.nersc_commands()
        self.assertEqual({k: len(v) for k, v in cmds.items()},
                         {"ws8_train": 6, "ws8_eval": 24, "ws8_linear": 177, "ws8_cost": 1})


if __name__ == "__main__":
    unittest.main()
