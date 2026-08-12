"""Data models shared across the analysis pipeline.

These dataclasses are the contract between the ``io -> baseline -> fit``
stages.  Every stage produces one of these objects (or consumes one), so the
stages never pass around loosely-typed raw arrays.  Keeping them in one module
means the CLI and the webapp both see the same result shapes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from numpy.typing import NDArray

XArray = NDArray  # dtype/ndim documented per-field below.


@dataclass
class Dialect:
    """How a raw spectrum file is structured.

    Attributes:
        delimiter: Field separator in the data rows (e.g. ``','``, ``'\\t'``).
        decimal: Decimal marker in numbers (``'.'`` or ``','``).
        skiprows: Number of leading non-data rows to skip.
        has_units_in_header: Whether the x-axis unit was found in a header.
        has_temp_in_header: Whether a temperature was found in a header.
        transposed: True when the first row carried more numeric cells than
            the data rows (transposed layout); v1 treats it as a header.
    """

    delimiter: str = ','
    decimal: str = '.'
    skiprows: int = 0
    has_units_in_header: bool = False
    has_temp_in_header: bool = False
    transposed: bool = False


@dataclass
class Spectrum:
    """A single parsed spectrum.

    Attributes:
        name: File stem, used in figure titles and output names.
        path: Source file path (may be a synthetic placeholder).
        x: X values, always sorted ascending, shape (n,).
        y: Raw intensities, shape (n,), matching ``x``.
        xunit: X-axis unit after any conversion: 'nm', 'eV' or 'meV'.
        temperature: Sample temperature in kelvin, or ``None`` if unknown.
        dialect: How the file was parsed (provenance).
    """

    name: str
    path: Path
    x: XArray
    y: XArray
    xunit: str = 'nm'
    temperature: float | None = None
    dialect: Dialect = field(default_factory=Dialect)


@dataclass
class BaselineResult:
    """Output of baseline estimation.

    Attributes:
        baseline: Estimated background, shape (n,), same length as ``x``.
        method: Baseline method used ('arpls' or 'poly').
        lam: Smoothness parameter used by arPLS.
        noise_sigma: Estimated noise level from the corrected residuals.
        converged: Whether the iterative solver converged.
        n_iter: Number of solver iterations.
    """

    baseline: XArray
    method: str = 'arpls'
    lam: float = 1e5
    noise_sigma: float = 0.0
    converged: bool = True
    n_iter: int = 0


@dataclass
class Peak:
    """One fitted emission peak.

    ``sigma``/``gamma`` are the Gaussian/Lorentzian widths of the underlying
    profile (gamma is ``None`` for pure Gaussian/Lorentzian models).
    ``eta`` is only set for the Pseudo-Voigt model.  Fitted peaks always have
    ``center > 0``; ``*_err`` fields are ``None`` when the covariance matrix
    was singular.

    Attributes:
        center: Peak position on the (converted) x-axis.
        center_err: Standard error of ``center``.
        fwhm: Full width at half maximum.
        fwhm_err: Standard error of ``fwhm``.
        amplitude: Peak height above the baseline.
        amplitude_err: Standard error of ``amplitude``.
        area: Integrated peak area.
        area_err: Standard error of ``area``.
        sigma: Gaussian width (Voigt/Gaussian/Pseudo-Voigt), or ``None``.
        gamma: Lorentzian width (Voigt/Lorentzian/Pseudo-Voigt), or ``None``.
        eta: Pseudo-Voigt mixing fraction, or ``None``.
    """

    center: float
    center_err: float | None
    fwhm: float
    fwhm_err: float | None
    amplitude: float
    amplitude_err: float | None
    area: float
    area_err: float | None
    sigma: float | None = None
    gamma: float | None = None
    eta: float | None = None


@dataclass
class FitResult:
    """Result of the multi-peak fit.

    Attributes:
        model: Line-shape model name ('voigt', 'gauss', 'lorentz',
            'pseudo-voigt').
        peaks: Fitted peaks, sorted by ``center``.
        y_fit: The summed model at every x point, shape (n,).
        rmse: Root mean square error of the fit.
        chi2: Reduced chi-squared of the fit (residuals / noise_sigma).
        converged: Whether the optimizer converged (not whether it is good).
        nfev: Number of optimizer function evaluations.
    """

    model: str
    peaks: list[Peak]
    y_fit: XArray
    rmse: float
    chi2: float
    converged: bool = True
    nfev: int = 0


@dataclass
class AnalysisResult:
    """Complete analysis of one spectrum.

    Attributes:
        spectrum: The parsed spectrum.
        baseline: Estimated baseline (or ``None`` if skipped).
        corrected: Baseline-subtracted (and normalized) signal, shape (n,).
        fit: Peak fit result (or ``None`` if skipped).
        figure_paths: Static figure paths keyed by kind, e.g. ``spectrum``.
    """

    spectrum: Spectrum
    baseline: BaselineResult | None
    corrected: XArray | None
    fit: FitResult | None
    figure_paths: dict[str, Path] = field(default_factory=dict)
