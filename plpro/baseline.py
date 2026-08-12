"""Baseline estimation for PL spectra.

The default method is **arPLS** (asymmetrically reweighted penalized least
squares; Baek et al., *Analyst* 140, 250, 2015).  It iteratively fits a smooth
baseline ``z`` that is penalized for curvature while weighting points above the
baseline (signal) toward zero and points below (noise) toward one, using a
smooth logistic reweighting driven by the mean/std of the negative residuals.
This makes it the modern default for fluorescence and Raman, where the signal
sits on a slowly varying background with no known shape.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.special import expit
from scipy.sparse.linalg import spsolve

from plpro.models import BaselineResult


def arpls(y: NDArray, lam: float = 1e5, max_iter: int = 50,
          tol: float = 1e-6) -> tuple[NDArray, int, bool]:
    """Fits an arPLS baseline.

    The signal is first scaled to ``[0, 1]`` so that ``lam`` is comparable
    across files regardless of their absolute intensity scale; the returned
    baseline is unscaled back to the input units.

    Args:
        y: Input signal, shape (n,).
        lam: Smoothness penalty (normalized scale); larger values give a more
            rigid baseline.  ``1e5`` is a good default.
        max_iter: Maximum reweighting iterations.
        tol: Convergence threshold on the relative weight change.

    Returns:
        Tuple of ``(baseline, n_iter, converged)``; ``baseline`` has shape
        ``(n,)`` and stays below the data at signal points.

    Raises:
        ValueError: If ``y`` has fewer than 3 points or is not finite.
    """
    values = np.asarray(y, dtype=np.float64)
    n = values.size
    if n < 3:
        raise ValueError(f'Need at least 3 points for a baseline, got {n=}.')
    if not np.all(np.isfinite(values)):
        raise ValueError('Input signal contains non-finite values.')

    # Scale to [0, 1] so lambda has the same meaning for every file.
    y_min = float(np.min(values))
    y_range = float(np.max(values) - y_min)
    if y_range <= 0:
        y_range = 1.0
    scaled = (values - y_min) / y_range

    # Second-difference matrix D (shape (n-2, n)); D^T D is the curvature
    # penalty.  Build once, reuse every iteration.
    diag = np.ones(n - 2)
    diff = sparse.diags([diag, -2.0 * diag, diag], offsets=[0, -1, -2],
                        shape=(n - 2, n), format='csc')
    penalty = (diff.T @ diff).tocsc()

    weights = np.ones(n)
    converged = False
    baseline_scaled = np.zeros(n)
    for iteration in range(max_iter):
        weight_matrix = sparse.diags(weights, format='csc')
        baseline_scaled = spsolve(weight_matrix + lam * penalty,
                                  weights * scaled)
        residual = scaled - baseline_scaled
        negative = residual[residual < 0]
        if negative.size == 0:
            converged = True
            break
        residual_mean = float(negative.mean())
        residual_std = float(negative.std())
        if residual_std < 1e-12:
            converged = True
            break
        # expit(-z) is the numerically stable form of 1/(1+exp(z)); it avoids
        # an overflow warning when the residual is large at signal peaks.
        new_weights = expit(-2.0 * (residual - (2.0 * residual_std
                                                - residual_mean))
                            / residual_std)
        weight_change = (np.abs(new_weights - weights).sum()
                         / max(weights.sum(), 1e-12))
        weights = new_weights
        if weight_change < tol:
            converged = True
            break
    else:
        converged = False

    baseline = baseline_scaled * y_range + y_min
    return baseline, iteration + 1, converged


def polynomial_baseline(x: NDArray, y: NDArray,
                        background_regions: Sequence[tuple[float, float]],
                        degree: int = 2) -> NDArray:
    """Fits a low-order polynomial through user-selected background regions.

    Args:
        x: X values, shape (n,).
        y: Signal values, shape (n,).
        background_regions: List of ``(xmin, xmax)`` intervals that contain
            only background (no signal).
        degree: Polynomial degree.

    Returns:
        Baseline evaluated at every ``x``, shape (n,).

    Raises:
        ValueError: If fewer than ``degree + 1`` points are selected.
    """
    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    mask = np.zeros(xs.size, dtype=bool)
    for xmin, xmax in background_regions:
        mask |= (xs >= xmin) & (xs <= xmax)
    if mask.sum() < degree + 1:
        raise ValueError(
            f'Background regions select only {int(mask.sum())} points, '
            f'fewer than the {degree + 1} needed for degree {degree}.')
    coefficients = np.polyfit(xs[mask], ys[mask], degree)
    return np.polyval(coefficients, xs)


def estimate_noise(residual: NDArray) -> float:
    """Estimates the noise level from a baseline-corrected residual.

    Uses the robust median absolute deviation of the (mostly noise) residual,
    scaled to a Gaussian sigma.

    Args:
        residual: Baseline-subtracted signal, shape (n,).

    Returns:
        Estimated noise sigma in the same units as ``residual``.
    """
    values = np.asarray(residual, dtype=np.float64)
    if values.size < 2:
        return 0.0
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    return 1.4826 * mad


def subtract_baseline(x: NDArray, y: NDArray,
                      method: str = 'arpls',
                      background_regions: Sequence[tuple[float, float]] = (),
                      degree: int = 2,
                      lam: float | None = None,
                      max_iter: int = 50) -> BaselineResult:
    """Subtracts a baseline from a spectrum.

    Args:
        x: X values, shape (n,).
        y: Raw signal, shape (n,).
        method: ``'arpls'`` (default) or ``'poly'``.
        background_regions: For ``'poly'``, background intervals.
        degree: Polynomial degree for ``'poly'``.
        lam: Smoothness penalty for ``'arpls'`` (normalized scale; default
            ``1e5``).
        max_iter: Maximum arPLS iterations.

    Returns:
        A BaselineResult with the estimated background and noise sigma.

    Raises:
        ValueError: If ``method`` is unknown.
    """
    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    if method == 'arpls':
        if lam is None:
            lam = 1e5
        baseline, n_iter, converged = arpls(ys, lam=lam, max_iter=max_iter)
        noise = estimate_noise(ys - baseline)
        return BaselineResult(baseline=baseline, method=method, lam=lam,
                              noise_sigma=noise, converged=converged,
                              n_iter=n_iter)
    if method == 'poly':
        baseline = polynomial_baseline(xs, ys, background_regions, degree)
        noise = estimate_noise(ys - baseline)
        return BaselineResult(baseline=baseline, method=method, lam=0.0,
                              noise_sigma=noise, converged=True, n_iter=0)
    raise ValueError(f'Unknown baseline method {method!r}; '
                     f"expected 'arpls' or 'poly'.")
