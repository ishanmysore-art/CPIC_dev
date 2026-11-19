"""
WS6 parity tests: the exact speedups must reproduce the original code.

* Factorized ConcatCritic: scores and gradients equal the original tile/concat
  implementation to 1e-5 (float32), with the same output orientation.
* Vectorized minibatches: bit-identical batches, in the same order, with the global
  torch RNG left in the same state, so whole training runs are bit-identical.
* Noise flag: on CPU, ``noise_on_device=True`` draws the identical stream.
* Full training (critic-only epoch + joint epoch, DCA-style init): per-step losses
  and final parameters match the original code to 1e-5.
* state_dict keys and module structure are unchanged.

``ConcatCritic.factorized = False`` and ``data.VECTORIZED_BATCHES = False`` select
the original code paths (``_forward_concat`` is the original forward, verbatim).
"""

import contextlib
import unittest

import numpy as np
import torch

from cpic.models import MLP, ConcatCritic
from cpic.multisession import BENCHMARK, make_cpic, random_critic_like, seed_everything
from cpic.utils import data as data_mod
from cpic.utils.data import PastFutureDataset, make_past_future_loader

TOL = 1e-5
# The predictive critic's last Linear bias; see test_critic_output_bias_is_a_gauge_direction.
CRITIC_OUTPUT_BIAS = "critic._f.4.bias"
TINY = dict(BENCHMARK, ydim=4, T=3, hidden_dim=32, batch_size=64, lr=1e-3)


@contextlib.contextmanager
def legacy_paths(critic=True, batches=True):
    """Explicitly select the original (True) or WS6 (False) critic and minibatch code paths."""
    old = ConcatCritic.factorized, data_mod.VECTORIZED_BATCHES
    ConcatCritic.factorized = not critic
    data_mod.VECTORIZED_BATCHES = not batches
    try:
        yield
    finally:
        ConcatCritic.factorized, data_mod.VECTORIZED_BATCHES = old


def assert_close(test, a, b, msg=""):
    a, b = torch.as_tensor(a), torch.as_tensor(b)
    test.assertEqual(a.shape, b.shape, msg)
    err = (a - b).abs().max().item() if a.numel() else 0.0
    scale = max(1.0, b.abs().max().item() if b.numel() else 0.0)
    test.assertLessEqual(err, TOL * scale, f"{msg}: max abs diff {err:.3g} (scale {scale:.3g})")


def series(n_bins, n_units, seed):
    rng = np.random.default_rng(seed)
    latent = np.cumsum(rng.normal(size=(n_bins, 3)), axis=0) * 0.1
    return latent @ rng.normal(size=(3, n_units)) + 0.3 * rng.normal(size=(n_bins, n_units))


class CriticParityTests(unittest.TestCase):
    def _pair(self, x_dim, y_dim, hidden, n_layers, seed=0):
        torch.manual_seed(seed)
        return ConcatCritic(x_dim, y_dim, hidden, n_layers=n_layers)

    def _check(self, x_dim, y_dim, hidden, n_layers, batch):
        critic = self._pair(x_dim, y_dim, hidden, n_layers)
        g = torch.Generator().manual_seed(1)
        x = torch.randn(batch, x_dim, generator=g)
        y = torch.randn(batch, y_dim, generator=g)
        weights = torch.randn(batch, batch, generator=g)  # arbitrary upstream gradient

        results = []
        for impl in (critic._forward_concat, critic._forward_factorized):
            critic.zero_grad()
            xr, yr = x.clone().requires_grad_(True), y.clone().requires_grad_(True)
            scores = impl(xr, yr)
            (scores * weights).sum().backward()
            results.append((scores.detach(), xr.grad, yr.grad,
                            {n: p.grad.clone() for n, p in critic.named_parameters()}))
        (s0, gx0, gy0, gp0), (s1, gx1, gy1, gp1) = results
        tag = f"x{x_dim} y{y_dim} h{hidden} L{n_layers} B{batch}"
        assert_close(self, s1, s0, f"scores {tag}")
        assert_close(self, gx1, gx0, f"dx {tag}")
        assert_close(self, gy1, gy0, f"dy {tag}")
        self.assertEqual(gp0.keys(), gp1.keys())
        for name in gp0:
            assert_close(self, gp1[name], gp0[name], f"d{name} {tag}")

    def test_scores_and_gradients_match_original(self):
        self._check(12, 12, 32, 1, 40)    # benchmark shape family (x_dim = y_dim = T*ydim)
        self._check(8, 20, 16, 1, 33)     # x_dim != y_dim (observation-space critic)
        self._check(10, 6, 24, 2, 17)     # deeper critic
        self._check(5, 5, 8, 0, 9)        # n_layers=0: Linear -> ReLU -> Linear

    def test_benchmark_size(self):
        # T*ydim = 4*32 = 128 per side, hidden 256, as in m1_scaling_benchmark (smaller batch).
        self._check(128, 128, 256, 1, 96)

    def test_orientation_entry_ab_scores_x_a_with_y_b(self):
        critic = self._pair(6, 4, 16, 1)
        x, y = torch.randn(7, 6), torch.randn(7, 4)
        scores = critic(x, y)
        direct = critic._f(torch.cat([x[2], y[5]])[None]).squeeze()
        assert_close(self, scores[2, 5], direct, "entry [2, 5]")
        self.assertEqual(tuple(scores.shape), (7, 7))

    def test_original_critic_is_the_default(self):
        # Nov 18 decision: over a full 10-epoch run the factorized critic drifts by about a
        # seed's worth (I_pred 1.919 vs 1.922), so the original path stays the default to
        # keep every earlier number reproducible; new experiments opt in explicitly.
        self.assertFalse(ConcatCritic.factorized)
        critic = self._pair(6, 6, 8, 1)
        x, y = torch.randn(5, 6), torch.randn(5, 6)
        self.assertTrue(torch.equal(critic(x, y), critic._forward_concat(x, y)))

    def test_state_dict_keys_and_modules_unchanged(self):
        critic = self._pair(12, 12, 32, 1)
        reference = MLP(24, 32, 1, 1, "relu")  # what ConcatCritic._f has always been
        self.assertEqual(list(critic.state_dict().keys()),
                         ["_f." + k for k in reference.state_dict().keys()])
        self.assertEqual(list(critic.state_dict().keys()),
                         ["_f.0.weight", "_f.0.bias", "_f.2.weight", "_f.2.bias",
                          "_f.4.weight", "_f.4.bias"])
        # MLP reuses one ReLU instance, which modules() lists once.
        self.assertEqual([type(m).__name__ for m in critic.modules()],
                         ["ConcatCritic", "Sequential", "Linear", "ReLU", "Linear", "Linear"])
        # A state_dict saved from a pre-WS6 critic loads strictly.
        other = self._pair(12, 12, 32, 1, seed=3)
        critic.load_state_dict(other.state_dict(), strict=True)
        x, y = torch.randn(4, 12), torch.randn(4, 12)
        assert_close(self, critic(x, y), other._forward_concat(x, y), "loaded critic")

    def test_random_critic_like_unchanged(self):
        critic = self._pair(12, 12, 32, 1)
        a = random_critic_like(critic, 7)
        torch.manual_seed(7)
        b = ConcatCritic(12, 12, 32, n_layers=1)  # reset_parameters order == construction order
        for k, v in b.state_dict().items():
            self.assertTrue(torch.equal(a.state_dict()[k], v), k)


class BatchParityTests(unittest.TestCase):
    def _datasets(self):
        single = PastFutureDataset([series(300, 5, 0)], window_size=3)
        multi = PastFutureDataset([series(120, 5, 1), series(57, 5, 2), series(200, 5, 3)], window_size=4)
        f32 = PastFutureDataset([series(150, 6, 4).astype(np.float32)], window_size=2)
        return {"single": single, "multi": multi, "float32": f32}

    def test_get_batch_equals_getitem(self):
        for name, ds in self._datasets().items():
            idx = np.random.default_rng(0).permutation(len(ds))[:50]
            past, future = ds.get_batch(idx)
            ref_p = np.stack([ds[i][0] for i in idx])
            ref_f = np.stack([ds[i][1] for i in idx])
            self.assertEqual(past.dtype, ref_p.dtype, name)
            self.assertTrue(np.array_equal(past, ref_p), name)
            self.assertTrue(np.array_equal(future, ref_f), name)
            self.assertTrue(past.flags.c_contiguous and future.flags.c_contiguous)
            with self.assertRaises(IndexError):
                ds.get_batch([len(ds)])

    def test_multi_segment_windows_never_cross_series(self):
        parts = [series(20, 3, s) for s in range(3)]
        ds = PastFutureDataset(parts, window_size=2)
        past, future = ds.get_batch(np.arange(len(ds)))
        k = 0
        for ts in parts:
            for i in range(len(ts) - 4):
                self.assertTrue(np.array_equal(past[k], ts[i:i + 2]))
                self.assertTrue(np.array_equal(future[k], ts[i + 2:i + 4]))
                k += 1
        self.assertEqual(k, len(ds))

    def test_mixed_dtypes_fall_back_to_per_item(self):
        ds = PastFutureDataset([series(30, 3, 0), series(30, 3, 1).astype(np.float32)], window_size=2)
        self.assertFalse(ds.supports_batching)
        loader = make_past_future_loader(ds, batch_size=8, shuffle=False)
        self.assertIsInstance(loader.dataset, PastFutureDataset)

    def _epochs(self, ds, shuffle, n_epochs=3):
        torch.manual_seed(123)
        loader = make_past_future_loader(ds, batch_size=32, shuffle=shuffle)
        batches = [[(p.clone(), f.clone()) for p, f in loader] for _ in range(n_epochs)]
        return batches, torch.get_rng_state()

    def test_loader_bit_identical_to_dataloader_same_order_and_rng(self):
        for name, ds in self._datasets().items():
            for shuffle in (True, False):
                new, rng_new = self._epochs(ds, shuffle)
                with legacy_paths(critic=False, batches=True):
                    old, rng_old = self._epochs(ds, shuffle)
                self.assertEqual(len(new), len(old))
                for e, (be_new, be_old) in enumerate(zip(new, old)):
                    self.assertEqual(len(be_new), len(be_old))
                    for (p1, f1), (p0, f0) in zip(be_new, be_old):
                        self.assertEqual(p1.dtype, p0.dtype)
                        self.assertTrue(torch.equal(p1, p0), f"{name} shuffle={shuffle} epoch {e}")
                        self.assertTrue(torch.equal(f1, f0), f"{name} shuffle={shuffle} epoch {e}")
                self.assertTrue(torch.equal(rng_new, rng_old), f"{name}: global RNG state diverged")


def train_run(X, init_weights, epochs=2, legacy_critic=False, legacy_batches=False, **cpic_kw):
    """Seeded tiny benchmark-style fit; returns per-step (loss, I_compress, I_pred) and final params."""
    steps = []
    with legacy_paths(critic=legacy_critic, batches=legacy_batches):
        seed_everything(0)
        model = make_cpic(X.shape[1], "cpu", TINY)
        model.noise_on_device = cpic_kw.get("noise_on_device", False)
        hook = model.register_forward_hook(
            lambda _m, _i, out: steps.append([float(t.detach().reshape(-1)[0]) for t in out]))
        with contextlib.redirect_stdout(None):
            best = model.fit(PastFutureDataset([X], window_size=TINY["T"]), init_weights=init_weights,
                             epochs=epochs, batch_size=TINY["batch_size"], lr=TINY["lr"],
                             early_stop=epochs + 1, verbose=False, compute_encoded_mean_stats=True)
        hook.remove()
    params = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return np.array(steps), params, best


class TrainingParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X = series(700, 8, 0)
        X = cls.X - cls.X.mean(0)
        # A fixed DCA-like init (orthonormal columns) so the critic-only warm-up phase runs.
        cls.W0 = np.linalg.qr(np.random.default_rng(1).normal(size=(8, TINY["ydim"])))[0]
        cls.X = X
        cls.legacy = train_run(X, cls.W0, legacy_critic=True, legacy_batches=True)

    def test_vectorized_batches_alone_are_bit_identical(self):
        steps, params, best = train_run(self.X, self.W0, legacy_critic=True, legacy_batches=False)
        steps0, params0, best0 = self.legacy
        self.assertTrue(np.array_equal(steps, steps0))
        for k in params0:
            self.assertTrue(torch.equal(params[k], params0[k]), k)
        self.assertEqual(best, best0)

    def test_full_ws6_training_matches_original(self):
        steps, params, best = train_run(self.X, self.W0)
        steps0, params0, best0 = self.legacy
        self.assertEqual(steps.shape, steps0.shape)
        self.assertGreater(len(steps), 10)
        assert_close(self, steps, steps0, "per-step (loss, I_compress, I_pred)")
        self.assertEqual(params.keys(), params0.keys())
        for k in params0:
            if k == CRITIC_OUTPUT_BIAS:
                continue  # gauge parameter: see test_critic_output_bias_is_a_gauge_direction
            assert_close(self, params[k], params0[k], k)
        assert_close(self, torch.tensor(best), torch.tensor(best0), "fit() return values")
        # The output bias only drifts by Adam steps on roundoff (each step moves it <= ~lr).
        n_steps = len(steps)
        drift = (params[CRITIC_OUTPUT_BIAS] - params0[CRITIC_OUTPUT_BIAS]).abs().max().item()
        self.assertLessEqual(drift, 1.01 * TINY["lr"] * n_steps)

    def test_critic_output_bias_is_a_gauge_direction(self):
        """
        The InfoNCE lower bound uses diag(S) - logsumexp_j(S): adding a constant c to all
        scores cancels, so the critic's final bias has exactly zero gradient and no
        effect on the loss. In float32 its gradient is roundoff (~1e-8), and Adam
        normalizes any nonzero gradient to a step of ~lr, so this one parameter performs
        a roundoff-driven walk that differs between ANY two float implementations
        (including the legacy code on two CPU types), without changing any loss.
        """
        torch.manual_seed(0)
        critic = ConcatCritic(12, 12, 32)
        x, y = torch.randn(64, 12), torch.randn(64, 12)
        from cpic.mi import infonce_lower_bound
        bound = infonce_lower_bound(critic(x, y))
        bound.backward()
        bias_grad = critic._f[-1].bias.grad.abs().item()
        weight_grad = critic._f[-1].weight.grad.abs().max().item()
        self.assertLess(bias_grad, 1e-6 * max(1.0, weight_grad))
        with torch.no_grad():
            critic._f[-1].bias += 3.7
            shifted = infonce_lower_bound(critic(x, y))
        assert_close(self, shifted, bound.detach(), "bound after shifting the output bias")

    def test_noise_on_device_is_identical_on_cpu(self):
        steps, params, _ = train_run(self.X, self.W0, legacy_critic=True, legacy_batches=True,
                                     noise_on_device=True)
        steps0, params0, _ = self.legacy
        self.assertTrue(np.array_equal(steps, steps0))
        for k in params0:
            self.assertTrue(torch.equal(params[k], params0[k]), k)

    def test_noise_flag_defaults_to_legacy(self):
        self.assertFalse(make_cpic(8, "cpu", TINY).noise_on_device)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA only")
class CudaTests(unittest.TestCase):
    def test_critic_parity_on_gpu(self):
        torch.manual_seed(0)
        critic = ConcatCritic(128, 128, 256).cuda()
        x, y = torch.randn(256, 128, device="cuda"), torch.randn(256, 128, device="cuda")
        prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            assert_close(self, critic._forward_factorized(x, y).cpu(), critic._forward_concat(x, y).cpu(),
                         "gpu scores")
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev

    def test_noise_on_device_uses_the_cuda_generator(self):
        model = make_cpic(8, "cuda", TINY)
        model.noise_on_device = True
        t = torch.zeros(64, TINY["T"], TINY["ydim"], device="cuda")
        torch.manual_seed(5)
        a = model._standard_normal_like(t)
        torch.manual_seed(5)
        b = torch.randn(t.shape, device="cuda")
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(a.device.type, "cuda")
        model.noise_on_device = False
        torch.manual_seed(5)
        c = model._standard_normal_like(t)
        torch.manual_seed(5)
        self.assertTrue(torch.equal(c.cpu(), torch.randn(t.shape)))


if __name__ == "__main__":
    unittest.main()
