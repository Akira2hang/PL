"""Serialization of analysis results into CSV reports.

Both the CLI (:mod:`plpro.cli`) and the webapp (:mod:`webapp.app`) build their
downloadable summary from the functions in this module, so adding a field to
the report never requires editing two front-ends.
"""

from __future__ import annotations

import csv
import io as _io
from collections.abc import Sequence

from plpro.models import AnalysisResult

# Per-peak summary columns (one row per fitted peak).
SUMMARY_HEADER = [
    'filename', 'temperature_K', 'xunit', 'model', 'n_peaks', 'peak_idx',
    'center', 'center_err', 'fwhm', 'fwhm_err', 'amplitude', 'amplitude_err',
    'area', 'area_err', 'rmse', 'converged',
]

# Peak-specific fields that stay blank when a file produced no peaks.
_EMPTY_PEAK_FIELDS = (
    'peak_idx', 'center', 'center_err', 'fwhm', 'fwhm_err',
    'amplitude', 'amplitude_err', 'area', 'area_err',
)


def summary_rows(result: AnalysisResult) -> list[dict[str, object]]:
    """Converts one AnalysisResult into per-peak summary rows.

    Args:
        result: An analyzed spectrum.

    Returns:
        One row dict per fitted peak (keyed by :data:`SUMMARY_HEADER`), or a
        single row with empty peak fields when no peaks were found.
    """
    spectrum = result.spectrum
    fit = result.fit
    common: dict[str, object] = {
        'filename': spectrum.name,
        'temperature_K': ('' if spectrum.temperature is None
                          else f'{spectrum.temperature:.1f}'),
        'xunit': spectrum.xunit,
        'model': fit.model if fit else '',
        'n_peaks': len(fit.peaks) if fit else 0,
        'rmse': f'{fit.rmse:.6g}' if fit else '',
        'converged': bool(fit.converged) if fit else '',
    }
    if fit is None or not fit.peaks:
        return [{**common, **{column: '' for column in _EMPTY_PEAK_FIELDS}}]

    rows = []
    for index, peak in enumerate(fit.peaks):
        rows.append({**common, **{
            'peak_idx': index,
            'center': f'{peak.center:.6g}',
            'center_err': ('' if peak.center_err is None
                           else f'{peak.center_err:.6g}'),
            'fwhm': f'{peak.fwhm:.6g}',
            'fwhm_err': ('' if peak.fwhm_err is None
                         else f'{peak.fwhm_err:.6g}'),
            'amplitude': f'{peak.amplitude:.6g}',
            'amplitude_err': ('' if peak.amplitude_err is None
                              else f'{peak.amplitude_err:.6g}'),
            'area': f'{peak.area:.6g}',
            'area_err': ('' if peak.area_err is None
                         else f'{peak.area_err:.6g}'),
        }})
    return rows


def summary_csv(results: Sequence[AnalysisResult],
                errors: Sequence[tuple[str, str]] = ()) -> str:
    """Builds the downloadable summary CSV as a single string.

    Args:
        results: Analyzed spectra.
        errors: ``(filename, message)`` pairs appended as error rows.

    Returns:
        CSV text headed by :data:`SUMMARY_HEADER`.
    """
    buffer = _io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=SUMMARY_HEADER)
    writer.writeheader()
    for result in results:
        writer.writerows(summary_rows(result))
    for filename, message in errors:
        # Only filename + message are set; the rest stay empty.
        writer.writerow({'filename': filename,
                         'converged': f'ERROR: {message}'})
    return buffer.getvalue()
