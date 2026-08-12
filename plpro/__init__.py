"""plpro: automated photoluminescence spectrum processing.

The public entry point is :func:`analyze_file`, which parses an instrument
text/CSV file, subtracts a baseline, normalizes, finds and fits the emission
peaks, and (optionally) writes static figures.  Both the CLI
(:mod:`plpro.cli`) and the webapp (:mod:`webapp.app`) call this same function
so the two front-ends never drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from plpro import baseline, fit, io, plot
from plpro.models import AnalysisResult, BaselineResult, FitResult, Spectrum
from plpro.process import normalize

__version__ = '0.1.0'

__all__ = ['analyze_file', 'analyze_spectrum', 'AnalyzeConfig',
           'AnalysisResult']


@dataclass
class AnalyzeConfig:
    """Processing options for :func:`analyze_file`.

    Attributes:
        xunit: Force the x-axis unit ('nm', 'eV', 'meV', 'cm-1'); ``None``
            keeps the auto-detected unit.
        temperature: Override the sample temperature in kelvin.
        baseline: Whether to subtract a baseline.
        baseline_method: ``'arpls'`` (default) or ``'poly'``.
        baseline_lambda: arPLS smoothness penalty (normalized scale);
            ``None`` uses the default ``1e5``.
        background_regions: For ``'poly'``, list of (xmin, xmax) intervals.
        normalize: ``'peak'`` (default), ``'area'`` or ``'none'``.
        smooth_window: Savitzky-Golay window for peak search.
        model: Line-shape model ('voigt', 'gauss', 'lorentz', 'pseudo-voigt').
        npeaks: ``'auto'`` or an integer peak count.
        prominence: Optional prominence threshold override.
        output_dir: Where static figures are written; ``None`` disables them.
        max_refinements: Residual-refinement rounds for shoulders.
    """

    xunit: str | None = None
    temperature: float | None = None
    baseline: bool = True
    baseline_method: str = 'arpls'
    baseline_lambda: float | None = None
    background_regions: Sequence[tuple[float, float]] = field(
        default_factory=tuple)
    normalize: str = 'peak'
    smooth_window: int = 5
    model: str = 'voigt'
    npeaks: int | str = 'auto'
    prominence: float | None = None
    output_dir: Path | None = None
    max_refinements: int = 2


def analyze_file(path: str | Path,
                 config: AnalyzeConfig | None = None) -> AnalysisResult:
    """Runs the full analysis pipeline on one spectrum file.

    Args:
        path: Path to a PL spectrum text/CSV file.
        config: Processing options; defaults to :class:`AnalyzeConfig`.

    Returns:
        An AnalysisResult holding the parsed spectrum, baseline, corrected
        signal, fitted peaks and any written figure paths.

    Raises:
        ValueError: If processing parameters are invalid.
    """
    settings = config or AnalyzeConfig()
    spectrum = io.read_spectrum(path, xunit=settings.xunit,
                                temperature=settings.temperature)
    return analyze_spectrum(spectrum, settings)


def analyze_spectrum(spectrum: Spectrum,
                     config: AnalyzeConfig | None = None) -> AnalysisResult:
    """Runs the analysis pipeline on an already-parsed spectrum.

    Used by the webapp, which parses uploads in memory via
    :func:`plpro.io.read_spectrum_text` and never writes them to disk.

    Args:
        spectrum: A parsed Spectrum.
        config: Processing options; defaults to :class:`AnalyzeConfig`.

    Returns:
        An AnalysisResult holding the baseline, corrected signal, fitted
        peaks and any written figure paths.
    """
    settings = config or AnalyzeConfig()
    if settings.baseline:
        baseline_result = baseline.subtract_baseline(
            spectrum.x, spectrum.y, method=settings.baseline_method,
            background_regions=settings.background_regions,
            lam=settings.baseline_lambda)
        corrected = spectrum.y - baseline_result.baseline
    else:
        baseline_result = None
        corrected = spectrum.y

    corrected = normalize(corrected, settings.normalize)

    fit_result: FitResult | None = None
    if corrected.size >= 5:
        fit_result = fit.find_and_fit(
            spectrum.x, corrected, model=settings.model,
            npeaks=settings.npeaks, prominence=settings.prominence,
            noise_sigma=(baseline_result.noise_sigma
                         if baseline_result is not None else 0.0),
            max_refinements=settings.max_refinements,
            smooth_window=settings.smooth_window)

    result = AnalysisResult(spectrum=spectrum, baseline=baseline_result,
                            corrected=corrected, fit=fit_result)

    if settings.output_dir is not None:
        result.figure_paths = _write_figures(result, settings.output_dir)
    return result


def _write_figures(result: AnalysisResult,
                   output_dir: Path) -> dict[str, Path]:
    """Writes static figures for one analyzed spectrum."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    figure_paths: dict[str, Path] = {}
    if result.baseline is not None:
        figure_paths['baseline'] = plot.plot_spectrum(
            result.spectrum, result.baseline.baseline,
            out_dir / f'{result.spectrum.name}_baseline.png')
    if result.fit is not None and result.corrected is not None:
        figure_paths['fit'] = plot.plot_fit(
            result, out_dir / f'{result.spectrum.name}_fit.png')
    return figure_paths
