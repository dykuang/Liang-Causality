"""Regression tests for one- and multi-step Liang--Kleeman estimators."""
import unittest

import numpy as np

from causality_estimation import causal_est_matrix, causality_est_with_sig_norm

try:
    import torch
    from Causality_est_torch import (
        LiangCausalityEstimator,
        causal_est_matrix as torch_causal_est_matrix,
    )
except ImportError:  # NumPy tests remain usable without the optional dependency.
    torch = None


def reference_moments(X, n_step, dt):
    """Direct aligned-moment calculation, independent of the public routines."""
    X = np.asarray(X, dtype=float)
    _, nt = X.shape
    step_dt = n_step * dt
    X0 = X[:, :-n_step]
    dX = (X[:, n_step:] - X[:, :-n_step]) / step_dt
    C = np.cov(X0)
    Xc = X0 - X0.mean(axis=1, keepdims=True)
    dXc = dX - dX.mean(axis=1, keepdims=True)
    dC = Xc @ dXc.T / (nt - 1 - n_step)
    B = np.linalg.solve(C, dC)
    cM = (C / np.diag(C)[None, :]) * B
    intercept = dX.mean(axis=1) - X0.mean(axis=1) @ B
    residual = dX - intercept[:, None] - B.T @ X0
    noise_sq = np.sum(residual**2, axis=1) * step_dt / (nt - n_step)
    normalizer = (np.sum(np.abs(cM), axis=0, keepdims=True)
                  + np.abs(noise_sq / (2 * np.diag(C)))[None, :])
    return cM, cM / normalizer


class NumpyRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(20261226)
        t = np.linspace(0, 3, 90)
        cls.X = np.vstack([
            np.sin(t) + 0.1 * np.cos(4 * t),
            0.4 * np.cos(t) - 0.2 * np.sin(2 * t),
            0.1 * t + 0.2 * np.sin(3 * t),
        ])
        cls.X += 0.01 * rng.standard_normal(cls.X.shape)

    def test_multi_step_moments_and_fast_legacy_agreement(self):
        for n_step in (1, 2, 3):
            with self.subTest(n_step=n_step):
                expected_cM, expected_norm = reference_moments(self.X, n_step, 0.2)
                fast = causal_est_matrix(self.X, n_step=n_step, dt=0.2)
                legacy = causality_est_with_sig_norm(
                    self.X.T.copy(), n_step=n_step, dt=0.2)
                np.testing.assert_allclose(fast[0], expected_cM, rtol=0, atol=2e-14)
                np.testing.assert_allclose(fast[2], expected_norm, rtol=0, atol=2e-14)
                np.testing.assert_allclose(legacy[0], fast[0].T, rtol=0, atol=2e-14)
                np.testing.assert_allclose(legacy[1], fast[1].T, rtol=0, atol=2e-13)
                np.testing.assert_allclose(legacy[2], fast[2].T, rtol=0, atol=2e-14)

    def test_readme_one_step_example(self):
        rng = np.random.default_rng(42)
        xy = np.zeros((1001, 2))
        xy[0] = [0, 1]
        for i in range(1000):
            xy[i + 1, 0] = xy[i, 1] * 0.1 + xy[i, 0] + 0.01 * rng.standard_normal()
            xy[i + 1, 1] = -0.1 * xy[i, 1] + xy[i, 1] + 0.01 * rng.standard_normal()
        expected_cM, expected_norm = reference_moments(xy.T, 1, 0.1)
        fast = causal_est_matrix(xy.T, n_step=1, dt=0.1)
        legacy = causality_est_with_sig_norm(xy.copy(), n_step=1, dt=0.1)
        np.testing.assert_allclose(fast[0], expected_cM, rtol=0, atol=2e-14)
        np.testing.assert_allclose(fast[2], expected_norm, rtol=0, atol=2e-14)
        for new, old in zip(fast, legacy):
            np.testing.assert_allclose(new, old.T, rtol=0, atol=2e-13)
        np.testing.assert_array_equal(
            np.abs(fast[0]) > np.sqrt(fast[1]) * 2.56,
            np.array([[False, False], [True, True]]),
        )

    def test_invalid_n_step_is_rejected(self):
        for n_step in (0, -1, self.X.shape[1] - 1, self.X.shape[1], 1.5):
            with self.subTest(n_step=n_step):
                with self.assertRaises(ValueError):
                    causal_est_matrix(self.X, n_step=n_step)
                with self.assertRaises(ValueError):
                    causality_est_with_sig_norm(self.X.T, n_step=n_step)


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TorchRegressionTests(unittest.TestCase):
    def test_function_and_module_match_numpy_multi_step(self):
        X = NumpyRegressionTests.X
        tensor = torch.tensor(X, dtype=torch.float64)
        for n_step in (1, 2, 3):
            with self.subTest(n_step=n_step):
                expected = causal_est_matrix(X, n_step=n_step, dt=0.2)
                function_result = torch_causal_est_matrix(
                    tensor, n_step=n_step, dt=0.2, device="cpu")
                module_result = LiangCausalityEstimator(
                    n_step=n_step, dt=0.2)(tensor.unsqueeze(0))
                for actual, wanted in zip(function_result, expected):
                    np.testing.assert_allclose(
                        actual.cpu().numpy(), wanted, rtol=0, atol=2e-9)
                for actual, wanted in zip(module_result[0], expected):
                    np.testing.assert_allclose(
                        actual.cpu().numpy(), wanted, rtol=0, atol=2e-9)

    def test_module_rejects_invalid_n_step(self):
        tensor = torch.tensor(NumpyRegressionTests.X[None], dtype=torch.float64)
        for n_step in (0, -1, tensor.shape[-1] - 1, tensor.shape[-1], 1.5):
            with self.subTest(n_step=n_step):
                with self.assertRaises(ValueError):
                    LiangCausalityEstimator(n_step=n_step)(tensor)


if __name__ == "__main__":
    unittest.main()
