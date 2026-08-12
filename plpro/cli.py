"""Batch-processing command line driver.

Usage::

    python -m plpro <data_dir> [-o OUTPUT_DIR] [--model voigt] [--npeaks auto]

Processes every supported spectrum file in ``data_dir``, writes per-file
figures plus ``summary.csv`` and ``errors.csv`` into ``output_dir``.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Sequence

from plpro import AnalyzeConfig, analyze_file
from plpro.models import AnalysisResult

_SUPPORTED_EXTENSIONS = ('.txt', '.csv', '.dat', '.asc')

_SUMMARY_HEADER = [
    'filename', 'temperature_K', 'xunit', 'model', 'n_peaks', 'peak_idx',
    'center', 'center_err', 'fwhm', 'fwhm_err', 'amplitude', 'amplitude_err',
    'area', 'area_err', 'rmse', 'converged',
]


def build_parser() -> argparse.ArgumentParser:
    """Builds the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog='python -m plpro',
        description='Automated PL spectrum processing (baseline, '
                    'normalization, peak fitting).')
    parser.add_argument('input_dir', type=Path,
                        help='Directory containing PL spectrum files.')
    parser.add_argument('-o', '--output-dir', type=Path, default=None,
                        help='Output directory (default: <input_dir>/output).')
    parser.add_argument('--xunit', choices=['nm', 'eV', 'meV', 'cm-1'],
                        default=None, help='Force the x-axis unit.')
    parser.add_argument('--temperature', type=float, default=None,
                        help='Override the sample temperature in kelvin.')
    parser.add_argument('--no-baseline', action='store_true',
                        help='Skip baseline subtraction.')
    parser.add_argument('--baseline', choices=['arpls', 'poly'],
                        default='arpls', help='Baseline method.')
    parser.add_argument('--baseline-lambda', type=float, default=None,
                        help='arPLS smoothness penalty.')
    parser.add_argument('--background-region', action='append',
                        default=[], metavar='XMIN,XMAX',
                        help='Background region for --baseline poly '
                             '(repeatable).')
    parser.add_argument('--normalize', choices=['peak', 'area', 'none'],
                        default='peak', help='Normalization mode.')
    parser.add_argument('--smooth-window', type=int, default=5,
                        help='Savitzky-Golay window for peak search.')
    parser.add_argument('--model', choices=['voigt', 'gauss', 'lorentz',
                                            'pseudo-voigt'],
                        default='voigt', help='Line-shape model.')
    parser.add_argument('--npeaks', default='auto',
                        help='Peak count: "auto" or an integer.')
    parser.add_argument('--prominence', type=float, default=None,
                        help='Override the peak prominence threshold.')
    return parser


def _parse_regions(raw: Sequence[str]) -> list[tuple[float, float]]:
    regions: list[tuple[float, float]] = []
    for token in raw:
        parts = token.split(',')
        if len(parts) != 2:
            raise argparse.ArgumentTypeError(
                f'Background region must be XMIN,XMAX, got {token!r}.')
        regions.append((float(parts[0]), float(parts[1])))
    return regions


def _config_from_args(args: argparse.Namespace) -> AnalyzeConfig:
    npeaks: int | str = args.npeaks
    if args.npeaks.isdigit():
        npeaks = int(args.npeaks)
    output_dir = (args.output_dir or args.input_dir / 'output').resolve()
    return AnalyzeConfig(
        xunit=args.xunit,
        temperature=args.temperature,
        baseline=not args.no_baseline,
        baseline_method=args.baseline,
        baseline_lambda=args.baseline_lambda,
        background_regions=_parse_regions(args.background_region),
        normalize=args.normalize,
        smooth_window=args.smooth_window,
        model=args.model,
        npeaks=npeaks,
        prominence=args.prominence,
        output_dir=output_dir,
    )


def _summary_rows(result: AnalysisResult) -> list[dict[str, object]]:
    spectrum = result.spectrum
    fit = result.fit
    common = {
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
        return [{**common, **{column: '' for column in (
            'peak_idx', 'center', 'center_err', 'fwhm', 'fwhm_err',
            'amplitude', 'amplitude_err', 'area', 'area_err')}}]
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


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; returns the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    input_dir = args.input_dir.resolve()
    if not input_dir.is_dir():
        print(f'Input directory not found: {input_dir}', file=sys.stderr)
        return 1
    output_dir = (args.output_dir or input_dir / 'output').resolve()

    files = sorted(
        path for path in input_dir.iterdir()
        if path.suffix.lower() in _SUPPORTED_EXTENSIONS)
    if not files:
        print(f'No {", ".join(_SUPPORTED_EXTENSIONS)} files found in '
              f'{input_dir}.', file=sys.stderr)
        return 1

    config = _config_from_args(args)
    results: list[AnalysisResult] = []
    errors: list[tuple[str, str]] = []
    for file_path in files:
        try:
            result = analyze_file(file_path, config)
        except (ValueError, OSError) as exc:
            errors.append((file_path.name, str(exc)))
            print(f'ERROR {file_path.name}: {exc}', file=sys.stderr)
            continue
        results.append(result)
        print(f'OK   {file_path.name}: {len(result.fit.peaks) if result.fit else 0} peaks')

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / 'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=_SUMMARY_HEADER)
        writer.writeheader()
        for result in results:
            writer.writerows(_summary_rows(result))
    with (output_dir / 'errors.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['filename', 'error'])
        writer.writerows(errors)

    if results:
        from plpro import plot
        plot.plot_overlay(results, output_dir / 'overlay.png')

    print(f'\nProcessed {len(results)} files, {len(errors)} errors.')
    print(f'Summary:    {output_dir / "summary.csv"}')
    print(f'Errors:     {output_dir / "errors.csv"}')
    print(f'Figures:    {output_dir}')
    return 0 if results else 1


if __name__ == '__main__':
    sys.exit(main())
