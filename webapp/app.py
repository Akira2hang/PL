"""Flask webapp: interactive PL spectrum analysis in the browser.

One synchronous endpoint: ``POST /api/analyze`` accepts a batch of uploaded
spectrum files, runs :func:`plpro.analyze_file` on each in memory, and returns
compact JSON (traces decimated for the browser, fit results, and plotly figure
dicts).  The client renders everything with the local ``plotly.min.js``, so
the whole app works fully offline on ``127.0.0.1``.
"""

from __future__ import annotations

import io as io_module
import sys
from collections.abc import Sequence
from pathlib import Path

# Ensure the project root is importable no matter how this script is launched
# (``python webapp/app.py`` puts webapp/ on sys.path, not the project root).
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.datastructures import FileStorage

from plpro import AnalyzeConfig, analyze_spectrum, io

MAX_CONTENT_LENGTH = 256 * 1024 * 1024  # 256 MB
MAX_POINTS = 2000  # decimation target for browser traces

_here = Path(__file__).resolve().parent


def create_app() -> Flask:
    """Builds the Flask application."""
    static_dir = _here / 'static'
    app = Flask(__name__, static_folder=str(static_dir))
    app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

    @app.get('/')
    def index():
        """Serves the single-page front-end."""
        return send_from_directory(static_dir, 'index.html')

    @app.get('/<path:asset>')
    def static_assets(asset: str):
        """Serves the front-end assets at root paths (plotly.min.js, app.js)."""
        return send_from_directory(static_dir, asset)

    @app.get('/api/health')
    def health():
        """Simple liveness probe."""
        return jsonify({'status': 'ok'}), 200

    @app.post('/api/analyze')
    def analyze():
        """Analyzes uploaded spectrum files and returns the results."""
        config = _config_from_request(request)
        uploads: list[FileStorage] = request.files.getlist('files[]')
        if not uploads:
            return jsonify({'error': 'No files uploaded.'}), 400

        files_result = []
        errors: list[dict[str, str]] = []
        for upload in uploads:
            filename = upload.filename or 'unnamed'
            try:
                text = io.decode_bytes(upload.read())
                spectrum = io.read_spectrum_text(
                    text, name=filename, xunit=config.xunit,
                    temperature=config.temperature)
                result = analyze_spectrum(spectrum, config)
                files_result.append(_result_to_json(result))
            except (ValueError, OSError) as exc:
                errors.append({'filename': filename, 'error': str(exc)})

        summary_csv = _build_summary_csv(files_result, errors)
        return jsonify({
            'files': files_result,
            'errors': errors,
            'summary_csv': summary_csv,
        })

    return app


def _config_from_request(request: object) -> AnalyzeConfig:
    """Reads optional analysis parameters from the form fields."""
    args = request.form
    return AnalyzeConfig(
        xunit=_optional(args.get('xunit')),
        baseline=args.get('baseline', '1') != '0',
        baseline_method=args.get('baseline_method', 'arpls'),
        normalize=args.get('normalize', 'peak'),
        model=args.get('model', 'voigt'),
        npeaks=_parse_npeaks(args.get('npeaks')),
        prominence=_optional_float(args.get('prominence')),
    )


def _optional(value: object) -> str | None:
    return value if value not in (None, '', 'null') else None


def _optional_float(value: object) -> float | None:
    parsed = _optional(value)
    if parsed is None:
        return None
    try:
        return float(parsed)
    except ValueError:
        return None


def _parse_npeaks(value: object) -> int | str:
    if value in (None, '', 'auto', 'null'):
        return 'auto'
    try:
        return int(value)
    except ValueError:
        return 'auto'


def _decimate(x: Sequence[float], y: Sequence[float]
              ) -> tuple[list[float], list[float]]:
    """Reduces a trace to at most MAX_POINTS points for the browser."""
    n = len(x)
    if n <= MAX_POINTS:
        return list(x), list(y)
    step = n / MAX_POINTS
    indices = [int(i * step) for i in range(MAX_POINTS)]
    if indices[-1] != n - 1:
        indices.append(n - 1)
    return [x[i] for i in indices], [y[i] for i in indices]


def _result_to_json(result: object) -> dict:
    """Serializes an AnalysisResult into the browser payload."""
    spectrum = result.spectrum
    fit_result = result.fit
    baseline = result.baseline.baseline if result.baseline else None
    corrected = result.corrected if result.corrected is not None else None

    x = spectrum.x.tolist()
    traces = {
        'y_raw': spectrum.y,
        'y_baseline': baseline,
        'y_corrected': corrected,
        'y_fit': fit_result.y_fit if fit_result else None,
    }
    decimated_x = x
    decimated: dict[str, list[float] | None] = {}
    for key, values in traces.items():
        if values is None:
            decimated[key] = None
        else:
            decimated_x, decimated[key] = _decimate(x, values.tolist())

    components: list[dict] = []
    if fit_result is not None:
        from plpro import fit
        for peak in fit_result.peaks:
            _, component = _decimate(x, fit.component_curve(
                spectrum.x, fit_result.model, peak).tolist())
            components.append({'center': peak.center, 'y': component})

    return {
        'filename': spectrum.name,
        'temperature_K': spectrum.temperature,
        'xunit': spectrum.xunit,
        'dialect': {
            'delimiter': spectrum.dialect.delimiter,
            'decimal': spectrum.dialect.decimal,
        },
        'x': decimated_x,
        'y_raw': decimated['y_raw'],
        'y_baseline': decimated['y_baseline'],
        'y_corrected': decimated['y_corrected'],
        'y_fit': decimated['y_fit'],
        'rmse': fit_result.rmse if fit_result else None,
        'converged': fit_result.converged if fit_result else None,
        'model': fit_result.model if fit_result else None,
        'n_peaks': len(fit_result.peaks) if fit_result else 0,
        'peaks': [{
            'center': peak.center,
            'center_err': peak.center_err,
            'fwhm': peak.fwhm,
            'fwhm_err': peak.fwhm_err,
            'amplitude': peak.amplitude,
            'amplitude_err': peak.amplitude_err,
            'area': peak.area,
            'area_err': peak.area_err,
            'sigma': peak.sigma,
            'gamma': peak.gamma,
            'eta': peak.eta,
        } for peak in fit_result.peaks] if fit_result else [],
        'components': components,
    }


def _build_summary_csv(files_result: list[dict], errors: list[dict]) -> str:
    """Builds the downloadable summary CSV string."""
    import csv
    buffer = io_module.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(['filename', 'temperature_K', 'xunit', 'n_peaks',
                     'peak_idx', 'center', 'fwhm', 'amplitude', 'area'])
    for item in files_result:
        for index, peak in enumerate(item['peaks']):
            writer.writerow([
                item['filename'],
                item['temperature_K'] if item['temperature_K'] else '',
                item['xunit'],
                item['n_peaks'],
                index,
                f"{peak['center']:.6g}",
                f"{peak['fwhm']:.6g}",
                f"{peak['amplitude']:.6g}",
                f"{peak['area']:.6g}",
            ])
    for error in errors:
        writer.writerow([error['filename'], '', '', 0, '', 'error',
                         error['error']])
    return buffer.getvalue()


app = create_app()


if __name__ == '__main__':
    host = '127.0.0.1'
    port = 8000
    print(f'PL processing webapp: http://{host}:{port}')
    app.run(host=host, port=port, debug=False)
