"""Static figure generation (CLI output) with matplotlib.

Interactive figures for the webapp are produced separately with plotly; this
module only backs the ``python -m plpro`` batch driver.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use('Agg')  # headless-safe backend
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from plpro.fit import component_curve
from plpro.models import AnalysisResult, Spectrum


def _save(figure: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def plot_spectrum(spectrum: Spectrum, baseline: NDArray | None,
                  out_path: Path) -> Path:
    """Plots the raw spectrum with its estimated baseline.

    Args:
        spectrum: Parsed spectrum.
        baseline: Estimated baseline (optional).
        out_path: Output PNG path.

    Returns:
        The written ``out_path``.
    """
    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.plot(spectrum.x, spectrum.y, label='raw', lw=1.2)
    if baseline is not None:
        axis.plot(spectrum.x, baseline, '--', color='#d62728',
                  label='baseline', lw=1.2)
    axis.set_xlabel(f'x ({spectrum.xunit})')
    axis.set_ylabel('intensity (a.u.)')
    axis.set_title(spectrum.name)
    axis.legend()
    return _save(figure, out_path)


def plot_fit(result: AnalysisResult, out_path: Path) -> Path:
    """Plots the baseline-corrected signal, total fit and components.

    Args:
        result: Analysis result (must contain a fit and corrected signal).
        out_path: Output PNG path.

    Returns:
        The written ``out_path``.
    """
    fit = result.fit
    if fit is None or result.corrected is None:
        raise ValueError('plot_fit requires a fit and corrected signal.')
    x = result.spectrum.x
    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.plot(x, result.corrected, label='corrected', lw=1.0, alpha=0.7)
    axis.plot(x, fit.y_fit, 'k-', label='total fit', lw=1.4)
    for peak in fit.peaks:
        component = component_curve(x, fit.model, peak)
        axis.plot(x, component, '--', lw=0.9, alpha=0.8)
        axis.axvline(peak.center, color='grey', lw=0.5, alpha=0.6)
    axis.set_xlabel(f'x ({result.spectrum.xunit})')
    axis.set_ylabel('intensity (a.u.)')
    axis.set_title(f"{result.spectrum.name}  "
                   f"[{len(fit.peaks)} peaks, {fit.model}]")
    axis.legend()
    return _save(figure, out_path)


def plot_overlay(results: Sequence[AnalysisResult], out_path: Path) -> Path:
    """Overlays normalized baseline-corrected signals for comparison.

    Args:
        results: Analyzed spectra.
        out_path: Output PNG path.

    Returns:
        The written ``out_path``.
    """
    figure, axis = plt.subplots(figsize=(8, 5))
    plotted = 0
    for result in results:
        if result.corrected is None:
            continue
        signal = result.corrected
        scale = float(np.max(signal)) if signal.size else 1.0
        if scale > 0:
            signal = signal / scale
        label = result.spectrum.name
        if result.spectrum.temperature is not None:
            label += f' ({result.spectrum.temperature:.0f} K)'
        axis.plot(result.spectrum.x, signal, lw=1.0, label=label)
        plotted += 1
    axis.set_xlabel(f'x ({results[0].spectrum.xunit})')
    axis.set_ylabel('normalized intensity')
    axis.set_title('Normalized overlay')
    if plotted:
        axis.legend(fontsize='small')
    return _save(figure, out_path)
