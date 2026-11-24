"""
CPIC.fit with a final minibatch of ONE window (n_windows = 1 mod batch_size).

The leave-one-out infonce_upper compression bound is 0/0 on a single window, which made every
epoch loss NaN and made fit raise (found on loco_20170213_02: 33,793 train windows = 66 x 512 + 1).
Such a minibatch is now skipped. Runs without a size-1 remainder never enter the new branch.
"""

import unittest

import numpy as np
import torch

from cpic.multisession import fit_standard, make_cpic
from cpic.utils.data import PastFutureDataset

TINY = {"ydim": 2, "T": 2, "beta": 1e-3, "hidden_dim": 16, "batch_size": 32, "lr": 1e-3,
        "epochs": 3, "n_init_dca": 1}


def toy(n, d=6, seed=0):
    rng = np.random.default_rng(seed)
    z = np.cumsum(rng.normal(size=(n, 2)), axis=0)
    X = z @ rng.normal(size=(2, d)) + 0.5 * rng.normal(size=(n, d))
    return (X - X.mean(0)).astype(np.float32)


class SingleWindowBatchTests(unittest.TestCase):
    def n_windows(self, X):
        return len(PastFutureDataset([X], window_size=TINY["T"]))

    def test_remainder_one_trains_finite(self):
        X = toy(4 + 12 * 32 + 1)
        self.assertEqual(self.n_windows(X) % TINY["batch_size"], 1)
        model = fit_standard(X, "cpu", 0, cfg=TINY, use_dca=False)
        self.assertEqual(model.n_skipped_single_window_batches, TINY["epochs"])
        self.assertTrue(np.isfinite(model.final_mean_I_compress))
        self.assertTrue(np.isfinite(model.final_mean_I_predictive))
        for name, p in model.named_parameters():
            self.assertTrue(torch.isfinite(p).all(), name)

    def test_other_remainders_skip_nothing(self):
        for extra in (0, 2, 31):
            X = toy(4 + 12 * 32 + extra)
            model = fit_standard(X, "cpu", 0, cfg=TINY, use_dca=False)
            self.assertEqual(model.n_skipped_single_window_batches, 0)

    def test_single_window_bound_is_undefined(self):
        """The failure itself: the estimator returns NaN on one window (why the batch is skipped)."""
        model = make_cpic(6, "cpu", TINY)
        x = torch.as_tensor(toy(2 * TINY["T"])[None], dtype=torch.float32)
        with torch.no_grad():
            _, i_compress, _ = model(x[:, :TINY["T"]], x[:, TINY["T"]:])
        self.assertTrue(torch.isnan(i_compress).all())


if __name__ == "__main__":
    unittest.main()
