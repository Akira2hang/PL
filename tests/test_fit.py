"""Tests for peak seeding, fitting and error propagation."""

from __future__ import annotations

import numpy as np
import pytest

from plpro import fit


def _signal(x: np.ndarray, centers: np.ndarray, amplitudes: np.ndarray,
            fwhms: np.ndarray, noise_sigma: float,
            seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = np.zeros_like(x)
    for center, amplitude, fwhm in zip(centers, amplitudes, fwhms):
        sigma = fwhm / (2.0 * float(np.sqrt(2.0 * np.log(2.0))))
        y += amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2)
    return y + rng.normal(0.0, noise_sigma, x.size)


@pytest.mark.parametrize('noise_sigma', [0.003, 0.01])
def test_recovers_three_peaks(noise_sigma: float) -> None:
    centers = np.array([520.0, 610.0, 720.0])
    amplitudes = np.array([0.8, 1.0, 0.45])
    fwhms = np.array([22.0, 30.0, 26.0])
    x = np.linspace(450.0, 900.0, 900)
    y = _signal(x, centers, amplitudes, fwhms, noise_sigma)

    result = fit.find_and_fit(x, y, model='gauss', noise_sigma=noise_sigma)
    assert len(result.peaks) == 3
    for peak, center, amplitude, fwhm in zip(result.peaks, centers,
                                             amplitudes, fwhms):
        assert abs(peak.center - center) < 1.0
        assert abs(peak.amplitude - amplitude) / amplitude < 0.15
        assert abs(peak.fwhm - fwhm) / fwhm < 0.15
        assert result.rmse < 3 * noise_sigma


def test_recovers_shoulder_with_refinement() -> None:
    """Two overlapping peaks: the weaker one is a shoulder for find_peaks."""
    x = np.linspace(480.0, 720.0, 900)
    centers = np.array([600.0, 618.0])
    amplitudes = np.array([1.0, 0.5])
    fwhms = np.array([24.0, 18.0])
    y = _signal(x, centers, amplitudes, fwhms, 0.005, seed=3)

    result = fit.find_and_fit(x, y, model='gauss', noise_sigma=0.005)
    recovered = sorted(peak.center for peak in result.peaks)
    assert len(recovered) == 2
    assert abs(recovered[0] - 600.0) < 2.0
    assert abs(recovered[1] - 618.0) < 2.0


def test_npeaks_int_takes_largest() -> None:
    x = np.linspace(450.0, 900.0, 900)
    y = _signal(x, np.array([520.0, 610.0, 720.0]),
                np.array([0.5, 1.0, 0.3]),
                np.array([22.0, 30.0, 26.0]), 0.004, seed=9)
    result = fit.find_and_fit(x, y, model='gauss', npeaks=2,
                              noise_sigma=0.004)
    assert len(result.peaks) == 2
    centers = sorted(peak.center for peak in result.peaks)
    assert abs(centers[0] - 520.0) < 2.0  # second largest peak
    assert abs(centers[1] - 610.0) < 2.0  # largest peak


def test_voigt_fwhm_formula() -> None:
    # Pure Gaussian limit: gamma -> 0 gives the Gaussian FWHM.
    sigma = 10.0
    fwhm = fit.fwhm_of('voigt', sigma=sigma, gamma=1e-12)
    assert fwhm == pytest.approx(2.0 * 10.0 * np.sqrt(2 * np.log(2)),
                                 rel=1e-3)
    # Pure Lorentzian limit: sigma -> 0 gives 2*gamma.
    fwhm = fit.fwhm_of('voigt', sigma=1e-12, gamma=5.0)
    assert fwhm == pytest.approx(10.0, rel=1e-3)


def test_area_formulas() -> None:
    amplitude, sigma, gamma = 1.0, 5.0, 3.0
    assert fit.area_of('gauss', amplitude, sigma, None) == pytest.approx(
        amplitude * sigma * np.sqrt(2 * np.pi))
    assert fit.area_of('lorentz', amplitude, None, gamma) == pytest.approx(
        amplitude * np.pi * gamma)


def test_unknown_model_raises() -> None:
    x = np.linspace(0.0, 1.0, 50)
    y = np.zeros_like(x)
    with pytest.raises(ValueError):
        fit.find_and_fit(x, y, model='weird')


def test_empty_signal_returns_no_peaks() -> None:
    x = np.linspace(0.0, 1.0, 100)
    y = np.ones_like(x) * 0.5
    result = fit.find_and_fit(x, y, model='gauss')
    assert result.peaks == []
    assert result.rmse == 0.0
