"""Multi-peak line-shape fitting for PL spectra.

Peaks are seeded from :func:`scipy.signal.find_peaks`, then refined with
:func:`scipy.optimize.curve_fit`.  The default model is a true Voigt profile
(``scipy.special.voigt_profile``) with per-peak parameters
``(A, mu, sigma, gamma)`` where ``A`` is the peak height; it is exact and
avoids the eta/width degeneracy of Pseudo-Voigt.  Gaussian, Lorentzian and
Pseudo-Voigt models are also available.

The known blind spot of ``find_peaks`` is weak shoulders on a larger peak; a
residual-refinement pass re-runs peak finding on the fit residual and adds any
exceeding peak before refitting, up to ``max_refinements`` rounds.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import OptimizeWarning, curve_fit
from scipy.signal import find_peaks
from scipy.special import voigt_profile

from plpro.models import FitResult, Peak
from plpro.process import smooth

_MODELS = ('voigt', 'gauss', 'lorentz', 'pseudo-voigt')

_SQRT2LN2 = float(np.sqrt(2.0 * np.log(2.0)))  # 1.17741...
_GAUSS_FWHM_FACTOR = 2.0 * _SQRT2LN2


# --------------------------------------------------------------------------- #
# Line-shape primitives (all peak-height normalized to 1 at the centre)
# --------------------------------------------------------------------------- #
def _gauss(x: NDArray, mu: float, sigma: float) -> NDArray:
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def _lorentz(x: NDArray, mu: float, gamma: float) -> NDArray:
    return gamma**2 / ((x - mu) ** 2 + gamma**2)


def _voigt(x: NDArray, mu: float, sigma: float, gamma: float) -> NDArray:
    profile = voigt_profile(x - mu, sigma, gamma)
    peak = float(voigt_profile(0.0, sigma, gamma))
    return profile / peak


def _gauss_height(sigma: float) -> float:
    return 1.0


def _lorentz_height(gamma: float) -> float:
    return 1.0


def _voigt_height(sigma: float, gamma: float) -> float:
    return float(voigt_profile(0.0, sigma, gamma))


# --------------------------------------------------------------------------- #
# FWHM / area formulas
# --------------------------------------------------------------------------- #
def fwhm_of(model: str, sigma: float | None, gamma: float | None,
            eta: float | None = None) -> float:
    """FWHM of a single peak under ``model``.

    Args:
        model: One of ``_MODELS``.
        sigma: Gaussian width (ignored for pure Lorentzian).
        gamma: Lorentzian width (ignored for pure Gaussian).
        eta: Pseudo-Voigt mixing fraction.

    Returns:
        FWHM in the same x units as ``sigma``/``gamma``.
    """
    if model == 'gauss':
        return _GAUSS_FWHM_FACTOR * sigma
    if model == 'lorentz':
        return 2.0 * gamma
    if model == 'pseudo-voigt':
        # Shared width: both components have the same FWHM = 2*sigma*sqrt(2ln2).
        return _GAUSS_FWHM_FACTOR * sigma
    # Voigt: Olivero & Longbothum (1977) approximation.
    fwhm_gauss = _GAUSS_FWHM_FACTOR * sigma
    fwhm_lorentz = 2.0 * gamma
    return (0.5346 * fwhm_lorentz
            + float(np.sqrt(0.2166 * fwhm_lorentz**2 + fwhm_gauss**2)))


def area_of(model: str, amplitude: float, sigma: float | None,
            gamma: float | None, eta: float | None = None) -> float:
    """Integrated area of a peak-height-normalized profile.

    Args:
        model: One of ``_MODELS``.
        amplitude: Peak height.
        sigma: Gaussian width (ignored for pure Lorentzian).
        gamma: Lorentzian width (ignored for pure Gaussian).
        eta: Pseudo-Voigt mixing fraction.

    Returns:
        Integrated area under the peak.
    """
    if model == 'gauss':
        return amplitude * sigma * float(np.sqrt(2.0 * np.pi))
    if model == 'lorentz':
        return amplitude * np.pi * gamma
    if model == 'pseudo-voigt':
        gauss_area = amplitude * sigma * float(np.sqrt(2.0 * np.pi))
        lorentz_area = amplitude * np.pi * gamma
        return eta * gauss_area + (1.0 - eta) * lorentz_area
    # Voigt: profile is area-normalized, so height A -> area A / N(0).
    normalizer = float(voigt_profile(0.0, sigma, gamma))
    return amplitude / normalizer


# --------------------------------------------------------------------------- #
# Sum model evaluation
# --------------------------------------------------------------------------- #
def multi_peak(x: NDArray, params: Sequence[float], model: str,
               n_peaks: int) -> NDArray:
    """Evaluates a sum of ``n_peaks`` line shapes.

    Parameter layout depends on ``model``:
      * ``gauss``/``lorentz``: ``[A, mu, width]`` per peak.
      * ``voigt``: ``[A, mu, sigma, gamma]`` per peak.
      * ``pseudo-voigt``: ``[A, mu, sigma]`` per peak plus one trailing ``eta``.

    Args:
        x: Evaluation points, shape (n,).
        params: Flattened parameter vector.
        model: Line-shape model.
        n_peaks: Number of peaks.

    Returns:
        Summed model, shape (n,).
    """
    result = np.zeros_like(x, dtype=np.float64)
    offset = 0
    for _ in range(n_peaks):
        amplitude, mu = params[offset], params[offset + 1]
        if model == 'voigt':
            sigma, gamma = params[offset + 2], params[offset + 3]
            result += amplitude * _voigt(x, mu, sigma, gamma)
            offset += 4
        elif model == 'gauss':
            sigma = params[offset + 2]
            result += amplitude * _gauss(x, mu, sigma)
            offset += 3
        elif model == 'lorentz':
            gamma = params[offset + 2]
            result += amplitude * _lorentz(x, mu, gamma)
            offset += 3
        else:  # pseudo-voigt
            sigma = params[offset + 2]
            result += amplitude * _pseudo_voigt_peak(x, mu, sigma, params[-1])
            offset += 3
    return result


def _pseudo_voigt_peak(x: NDArray, mu: float, sigma: float,
                       eta: float) -> NDArray:
    gamma = sigma * _SQRT2LN2  # shared FWHM between components
    return eta * _gauss(x, mu, sigma) + (1.0 - eta) * _lorentz(x, mu, gamma)


def component_curve(x: NDArray, model: str, peak: Peak) -> NDArray:
    """Evaluates one fitted peak's line shape across ``x``.

    Args:
        x: Evaluation points, shape (n,).
        model: Line-shape model used for the fit.
        peak: A fitted Peak (its sigma/gamma/eta fields are used).

    Returns:
        The single-peak curve, shape (n,).
    """
    if model == 'voigt':
        return peak.amplitude * _voigt(x, peak.center, peak.sigma,
                                       peak.gamma)
    if model == 'gauss':
        return peak.amplitude * _gauss(x, peak.center, peak.sigma)
    if model == 'lorentz':
        return peak.amplitude * _lorentz(x, peak.center, peak.gamma)
    return peak.amplitude * _pseudo_voigt_peak(x, peak.center, peak.sigma,
                                               peak.eta)


# --------------------------------------------------------------------------- #
# Peak seeding
# --------------------------------------------------------------------------- #
def _default_prominence(y: NDArray, noise_sigma: float) -> float:
    amplitude = float(np.max(y) - np.min(y))
    # 5 sigma excludes noise peaks (whose prominence can reach ~4 sigma);
    # 0.03 of the amplitude keeps the threshold comparable across files.
    # The absolute floor kills float-epsilon artifacts on flat signals.
    return max(5.0 * noise_sigma, 0.03 * amplitude,
               1e-6 * max(amplitude, 1.0))


def _find_peak_seeds(x: NDArray, y: NDArray, noise_sigma: float,
                     prominence: float | None, npeaks: int | str,
                     min_width_samples: int = 2) -> list[dict[str, float]]:
    """Finds candidate peak seeds from ``y``.

    Args:
        x: X values, shape (n,).
        y: Baseline-corrected signal, shape (n,).
        noise_sigma: Noise level for the prominence threshold.
        prominence: Optional user-provided prominence threshold.
        npeaks: ``'auto'`` or an integer count.
        min_width_samples: Minimum peak width in samples (rejects spikes).

    Returns:
        List of seed dicts with ``mu``, ``amplitude`` and ``sigma``.
    """
    threshold = (prominence if prominence is not None
                 else _default_prominence(y, noise_sigma))
    peaks, properties = find_peaks(
        y, prominence=threshold, width=min_width_samples)
    if peaks.size == 0:
        return []

    if isinstance(npeaks, int):
        if npeaks <= 0:
            return []
        order = np.argsort(properties['prominences'])[::-1][:npeaks]
        peaks = peaks[order]
        widths = properties['widths'][order]
        prominences = properties['prominences'][order]
    else:
        widths = properties['widths']
        prominences = properties['prominences']

    dx = float(np.median(np.diff(x)))
    seeds = []
    for index, width_samples, prominence in zip(peaks, widths, prominences):
        fwhm_guess = max(width_samples * dx, 3.0 * dx)
        # Clamp the width seed so it never falls below the fit's lower bound
        # (which would make the initial guess invalid for curve_fit).
        sigma_seed = max(fwhm_guess / _GAUSS_FWHM_FACTOR, 2.0 * dx)
        seeds.append({
            'mu': float(x[index]),
            'amplitude': float(y[index]),
            'sigma': sigma_seed,
            'prominence': float(prominence),
        })
    # Strongest peaks first, so non-convergence retries drop the weakest.
    seeds.sort(key=lambda seed: seed['prominence'], reverse=True)
    return seeds


# --------------------------------------------------------------------------- #
# Bounds and initial guesses
# --------------------------------------------------------------------------- #
def _make_bounds(model: str, seeds: Sequence[dict[str, float]],
                 x: NDArray, y: NDArray) -> tuple[NDArray, NDArray]:
    """Builds per-peak parameter bounds.

    mu is confined to a window around its seed (preserving peak order without
    ordering-constrained parameters); widths are bounded away from zero to
    stop sub-pixel fits of noise and away from the full x range.
    """
    x_min = float(np.min(x))
    x_max = float(np.max(x))
    dx = float(np.median(np.diff(x)))
    amplitude_upper = 10.0 * max(float(np.max(y)), 1.0)
    width_lower = max(2.0 * dx, 1e-6 * (x_max - x_min))
    width_upper = 0.5 * (x_max - x_min)

    lower_bounds: list[float] = []
    upper_bounds: list[float] = []
    for seed in seeds:
        hwhm = 1.5 * _GAUSS_FWHM_FACTOR * seed['sigma']
        mu_low = max(x_min, seed['mu'] - hwhm)
        mu_high = min(x_max, seed['mu'] + hwhm)
        lower_bounds.extend([0.0, mu_low, width_lower])
        upper_bounds.extend([amplitude_upper, mu_high, width_upper])
        if model == 'voigt':
            lower_bounds.extend([width_lower])
            upper_bounds.extend([width_upper])
    if model == 'pseudo-voigt':
        lower_bounds.append(0.0)
        upper_bounds.append(1.0)
    return np.asarray(lower_bounds), np.asarray(upper_bounds)


def _make_initial(model: str, seeds: Sequence[dict[str, float]]) -> list[float]:
    """Builds the initial parameter vector from peak seeds."""
    initial: list[float] = []
    for seed in seeds:
        initial.extend([seed['amplitude'], seed['mu'], seed['sigma']])
        if model == 'voigt':
            initial.append(0.5 * seed['sigma'])  # split width between G and L
    if model == 'pseudo-voigt':
        initial.append(0.5)
    return initial


# --------------------------------------------------------------------------- #
# Error propagation
# --------------------------------------------------------------------------- #
def _fwhm_and_area(model: str, params: Sequence[float], index: int,
                   n_peaks: int) -> tuple[float, float]:
    """FWHM and area of peak ``index`` from the fitted parameter vector."""
    if model == 'voigt':
        amplitude, mu, sigma, gamma = params[4 * index:4 * index + 4]
    elif model == 'pseudo-voigt':
        amplitude, mu, sigma = params[3 * index:3 * index + 3]
        gamma = sigma * _SQRT2LN2
    else:
        amplitude, mu, width = params[3 * index:3 * index + 3]
        sigma = width if model == 'gauss' else None
        gamma = width if model == 'lorentz' else None
    eta = params[-1] if model == 'pseudo-voigt' else None
    fwhm = fwhm_of(model, sigma, gamma, eta)
    area = area_of(model, amplitude, sigma, gamma, eta)
    return fwhm, area


def _propagate_errors(model: str, params: NDArray, perr: NDArray,
                      index: int, n_peaks: int) -> tuple[float | None, ...]:
    """Standard errors of (fwhm, area) via finite-difference propagation."""
    fwhm, area = _fwhm_and_area(model, params, index, n_peaks)
    if not np.all(np.isfinite(perr)) or fwhm <= 0 or area <= 0:
        return None, None

    # Which parameters affect fwhm/area for this peak.
    if model == 'voigt':
        param_indices = [4 * index + 0, 4 * index + 2, 4 * index + 3]
    elif model == 'pseudo-voigt':
        param_indices = [3 * index, 3 * index + 2, -1]
    elif model == 'gauss':
        param_indices = [3 * index, 3 * index + 2]
    else:  # lorentz
        param_indices = [3 * index, 3 * index + 2]

    gradient_fwhm = np.zeros(len(param_indices))
    gradient_area = np.zeros(len(param_indices))
    for j, param_index in enumerate(param_indices):
        param_value = params[param_index]
        if abs(param_value) < 1e-12:
            continue
        step = param_value * 1e-4
        plus = params.copy()
        minus = params.copy()
        plus[param_index] += step
        minus[param_index] -= step
        fwhm_plus, area_plus = _fwhm_and_area(model, plus, index, n_peaks)
        fwhm_minus, area_minus = _fwhm_and_area(model, minus, index, n_peaks)
        gradient_fwhm[j] = (fwhm_plus - fwhm_minus) / (2.0 * step)
        gradient_area[j] = (area_plus - area_minus) / (2.0 * step)

    var_fwhm = sum((gradient_fwhm[j] * perr[param_indices[j]]) ** 2
                   for j in range(len(param_indices)))
    var_area = sum((gradient_area[j] * perr[param_indices[j]]) ** 2
                   for j in range(len(param_indices)))
    return float(np.sqrt(var_fwhm)), float(np.sqrt(var_area))


# --------------------------------------------------------------------------- #
# Fitting driver
# --------------------------------------------------------------------------- #
def find_and_fit(x: NDArray, y: NDArray, *, model: str = 'voigt',
                 npeaks: int | str = 'auto', prominence: float | None = None,
                 noise_sigma: float = 0.0, max_refinements: int = 2,
                 smooth_window: int = 5) -> FitResult:
    """Finds and fits the peaks of a baseline-corrected spectrum.

    Args:
        x: X values, shape (n,), sorted ascending.
        y: Baseline-corrected signal, shape (n,).
        model: Line-shape model (``'voigt'`` default).
        npeaks: ``'auto'`` uses the prominence threshold; an integer takes
            that many highest-prominence peaks.
        prominence: Optional override of the prominence threshold.
        noise_sigma: Noise level used to scale the prominence threshold.
        max_refinements: Rounds of residual-refinement for shoulders.
        smooth_window: Savitzky-Golay window for peak search only.

    Returns:
        A FitResult with peaks sorted by ``center``.

    Raises:
        ValueError: If ``model`` is unknown.
    """
    if model not in _MODELS:
        raise ValueError(
            f'Unknown model {model!r}; expected one of {_MODELS}.')
    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    if xs.size != ys.size or xs.size == 0:
        raise ValueError(
            f'x and y must be equal-length, non-empty arrays; '
            f'got {xs.size=} and {ys.size=}.')
    if not np.all(np.isfinite(ys)):
        raise ValueError('Signal contains non-finite values; cannot fit.')

    search_y = smooth(ys, smooth_window) if smooth_window >= 3 else ys
    seeds = _find_peak_seeds(xs, search_y, noise_sigma, prominence, npeaks)
    if not seeds:
        return FitResult(model=model, peaks=[], y_fit=np.zeros_like(xs),
                         rmse=0.0, chi2=0.0, converged=True, nfev=0)

    best_result = _fit_with_seeds(xs, ys, seeds, model, noise_sigma)
    # Residual refinement exists to recover weak shoulders automatically; it
    # is meaningless (and harmful) when the user fixed the peak count.  The
    # threshold is deliberately conservative (6 sigma) so that random noise
    # bumps in the residual are not mistaken for real peaks.
    residual_threshold = max(
        6.0 * noise_sigma, 0.05 * float(np.max(ys) - np.min(ys)))
    for _ in range(max_refinements if npeaks == 'auto' else 0):
        residual = ys - best_result.y_fit
        extra = _find_peak_seeds(xs, residual, noise_sigma,
                                 residual_threshold, 'auto')
        existing = [seed['mu'] for seed in seeds]
        fresh = [seed for seed in extra
                 if not any(abs(seed['mu'] - mu) < 2.0 * seed['sigma']
                            for mu in existing)]
        if not fresh:
            break
        seeds = seeds + fresh
        best_result = _fit_with_seeds(xs, ys, seeds, model, noise_sigma)

    best_result.peaks.sort(key=lambda peak: peak.center)
    return best_result


def _fit_with_seeds(x: NDArray, y: NDArray,
                    seeds: Sequence[dict[str, float]], model: str,
                    noise_sigma: float = 0.0) -> FitResult:
    """Runs curve_fit with the given seeds and builds a FitResult."""
    seeds = sorted(seeds, key=lambda seed: seed.get('prominence', 0.0),
                   reverse=True)
    n_peaks = len(seeds)
    x_mean = float(np.mean(x))
    x_centered = x - x_mean

    initial = _make_initial(model, seeds)
    mu_step = 4 if model == 'voigt' else 3
    for index in range(1, len(initial), mu_step):
        initial[index] -= x_mean  # center mu seeds
    lower, upper = _make_bounds(model, seeds, x, y)
    for index in range(1, len(lower), mu_step):
        lower[index] -= x_mean  # mu bounds must follow the centering
        upper[index] -= x_mean
    # Clamp so that e.g. the Voigt gamma seed (= 0.5 * sigma) can never fall
    # below the shared width lower bound at tiny seed widths.
    initial = np.clip(np.asarray(initial, dtype=np.float64), lower, upper)

    converged = True
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', OptimizeWarning)
            params, covariance = curve_fit(
                lambda xx, *p: multi_peak(xx, p, model, n_peaks),
                x_centered, y, p0=initial, bounds=(lower, upper),
                method='trf', maxfev=5000, x_scale='jac')
    except (RuntimeError, OptimizeWarning):
        # Retry without the lowest-prominence peak; report the smaller model.
        if n_peaks > 1:
            reduced = list(seeds[:-1])
            if reduced:
                return _fit_with_seeds(x, y, reduced, model, noise_sigma)
        converged = False
        params, covariance = np.asarray(initial), np.full(
            (len(initial), len(initial)), np.nan)

    params = np.asarray(params, dtype=np.float64)
    params[1::mu_step] += x_mean  # uncenter mu
    y_fit = multi_peak(x, params, model, n_peaks)
    residual = y - y_fit
    rmse = float(np.sqrt(np.mean(residual**2)))

    perr = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    peaks: list[Peak] = []
    for index in range(n_peaks):
        if model == 'voigt':
            amplitude, mu, sigma, gamma = params[4 * index:4 * index + 4]
        elif model == 'pseudo-voigt':
            amplitude, mu, sigma = params[3 * index:3 * index + 3]
            gamma = sigma * _SQRT2LN2
        else:
            amplitude, mu, width = params[3 * index:3 * index + 3]
            sigma = width if model == 'gauss' else None
            gamma = width if model == 'lorentz' else None
        eta = params[-1] if model == 'pseudo-voigt' else None

        fwhm = fwhm_of(model, sigma, gamma, eta)
        area = area_of(model, amplitude, sigma, gamma, eta)
        fwhm_err, area_err = _propagate_errors(
            model, params, perr, index, n_peaks)
        if model == 'voigt':
            center_err = float(perr[4 * index + 1])
            amplitude_err = float(perr[4 * index])
        elif model == 'pseudo-voigt':
            center_err = float(perr[3 * index + 1])
            amplitude_err = float(perr[3 * index])
        else:
            center_err = float(perr[3 * index + 1])
            amplitude_err = float(perr[3 * index])

        peaks.append(Peak(
            center=float(mu),
            center_err=center_err if np.isfinite(center_err) else None,
            fwhm=float(fwhm),
            fwhm_err=fwhm_err,
            amplitude=float(amplitude),
            amplitude_err=(amplitude_err if np.isfinite(amplitude_err)
                           else None),
            area=float(area),
            area_err=area_err,
            sigma=float(sigma) if sigma is not None else None,
            gamma=float(gamma) if gamma is not None else None,
            eta=float(eta) if eta is not None else None,
        ))

    chi2 = (float(np.sum((residual / max(noise_sigma, 1e-12)) ** 2))
            / max(1, y.size - len(params)))
    return FitResult(model=model, peaks=peaks, y_fit=y_fit, rmse=rmse,
                     chi2=chi2, converged=converged, nfev=0)
