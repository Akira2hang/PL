"""Tests for the arPLS / polynomial baselines."""

from __future__ import annotations

import numpy as np
import pytest

from plpro.baseline import arpls, estimate_noise, polynomial_baseline


def _synthetic(x: np.ndarray, background_coeffs: np.ndarray,
               peak_centers: np.ndarray, peak_amplitudes: np.ndarray,
               peak_fwhms: np.ndarray, noise_sigma: float,
               seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    background = np.polyval(background_coeffs, x)
    signal = np.zeros_like(x)
    for center, amplitude, fwhm in zip(peak_centers, peak_amplitudes,
                                       peak_fwhms):
        sigma = fwhm / (2.0 * float(np.sqrt(2.0 * np.log(2.0))))
        signal += amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2)
    return background + signal + rng.normal(0.0, noise_sigma, x.size)


def test_arpls_recovers_known_background() -> None:
    """On signal-free data the arPLS baseline must track the true curve."""
    x = np.linspace(400.0, 900.0, 1200)
    coeffs = np.array([3e-6, -2e-3, 0.9])
    true_background = np.polyval(coeffs, x)
    noise = np.random.default_rng(3).normal(0.0, 0.02, x.size)
    baseline, _, _ = arpls(true_background + noise, lam=1e6)
    rmse = float(np.sqrt(np.mean((baseline - true_background) ** 2)))
    assert rmse < 3 * 0.02  # within 3 sigma of the injected noise


def test_arpls_preserves_peaks() -> None:
    """Peaks must survive subtraction: corrected height >= 0.9 of truth."""
    x = np.linspace(450.0, 900.0, 900)
    y = _synthetic(x, np.array([5e-6, -1e-3, 0.6]),
                   np.array([520.0, 610.0, 720.0]),
                   np.array([0.8, 1.0, 0.45]),
                   np.array([22.0, 30.0, 26.0]), 0.01, seed=5)
    baseline, _, _ = arpls(y, lam=1e6)
    corrected = y - baseline
    for center, amplitude in zip([520.0, 610.0, 720.0], [0.8, 1.0, 0.45]):
        index = int(np.argmin(np.abs(x - center)))
        assert corrected[index] >= 0.9 * amplitude


def test_arpls_handles_flat_negative_and_bad_input() -> None:
    x = np.linspace(0.0, 10.0, 50)
    y = np.ones_like(x) * 5.0  # constant signal: residual std ~ 0
    baseline, n_iter, converged = arpls(y, max_iter=20)
    assert baseline.shape == y.shape
    assert converged
    assert n_iter >= 1
    with pytest.raises(ValueError):
        arpls(np.array([1.0, 2.0]))  # too few points
    with pytest.raises(ValueError):
        arpls(np.array([1.0, np.nan, 3.0]))


def test_polynomial_baseline() -> None:
    x = np.linspace(0.0, 100.0, 500)
    true = 0.1 * x + 2.0
    y = true + np.random.default_rng(0).normal(0.0, 0.01, x.size)
    baseline = polynomial_baseline(x, y, [(0.0, 40.0), (70.0, 100.0)],
                                   degree=1)
    assert np.allclose(baseline, true, atol=0.05)
    with pytest.raises(ValueError):
        polynomial_baseline(x, y, [(1.0, 1.5)], degree=3)  # too few points


def test_estimate_noise_matches_injected() -> None:
    rng = np.random.default_rng(7)
    residual = rng.normal(0.0, 0.02, 2000)
    estimate = estimate_noise(residual)
    assert 0.012 < estimate < 0.028  # robust, within a factor ~1.4
