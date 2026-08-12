"""End-to-end tests for the Flask webapp's /api/analyze endpoint."""

from __future__ import annotations

import io
import math

import pytest

from webapp.app import create_app


@pytest.fixture()
def client():
    """A Flask test client backed by the real app."""
    app = create_app()
    app.config['TESTING'] = True
    return app.test_client()


def _upload_payload(contents: bytes, filename: str,
                    **options) -> dict:
    """Builds a multipart form with one file plus analysis options."""
    payload = {
        'files[]': (io.BytesIO(contents), filename),
    }
    payload.update(options)
    return payload


def _gaussian_spectrum(n: int, x_start: float, x_step: float,
                       center: float, amplitude: float, fwhm: float,
                       background: float) -> str:
    """Builds one background + Gaussian spectrum as space-separated text."""
    sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    lines = []
    for i in range(n):
        x = x_start + i * x_step
        y = background + amplitude * math.exp(
            -0.5 * ((x - center) / sigma) ** 2)
        lines.append(f'{x:.4f} {y:.6f}')
    return '\n'.join(lines)


SPACE_DAT = _gaussian_spectrum(400, 500.0, 0.5, 600.0, 1.0, 24.0, 0.5)


def test_health(client) -> None:
    response = client.get('/api/health')
    assert response.status_code == 200
    assert response.get_json()['status'] == 'ok'


def test_analyze_no_files(client) -> None:
    response = client.post('/api/analyze', data={},
                           content_type='multipart/form-data')
    assert response.status_code == 400
    assert 'No files' in response.get_json()['error']


def test_analyze_single_file(client) -> None:
    payload = _upload_payload(SPACE_DAT.encode(), 'sample_T300K.dat',
                              model='gauss', normalize='peak')
    response = client.post('/api/analyze', data=payload,
                           content_type='multipart/form-data')
    assert response.status_code == 200
    data = response.get_json()
    assert len(data['files']) == 1
    assert data['errors'] == []
    result = data['files'][0]
    assert result['temperature_K'] == 300.0
    assert result['xunit'] == 'nm'
    assert result['n_peaks'] == 1
    assert abs(result['peaks'][0]['center'] - 600.0) < 2.0
    assert result['x'] and result['y_raw'] and result['y_fit']
    assert result['components']
    assert len(result['x']) <= 2000
    assert 'summary_csv' in data


def test_analyze_invalid_file_reports_error(client) -> None:
    payload = _upload_payload(b'not a spectrum at all', 'garbage.txt')
    response = client.post('/api/analyze', data=payload,
                           content_type='multipart/form-data')
    assert response.status_code == 200
    data = response.get_json()
    assert data['files'] == []
    assert len(data['errors']) == 1
    assert data['errors'][0]['filename'] == 'garbage.txt'


def test_analyze_european_comma(client) -> None:
    rows = _gaussian_spectrum(100, 1.0, 0.01, 1.8, 1.0, 0.12, 0.5)
    rows = rows.replace(' ', ';').replace('.', ',')  # ; delim, , decimal
    payload = _upload_payload(rows.encode(), 'eu_@80K.txt')
    response = client.post('/api/analyze', data=payload,
                           content_type='multipart/form-data')
    assert response.status_code == 200
    data = response.get_json()
    assert len(data['files']) == 1
    assert data['files'][0]['dialect']['delimiter'] == ';'
    assert data['files'][0]['dialect']['decimal'] == ','
    assert data['files'][0]['xunit'] == 'eV'
    assert data['files'][0]['n_peaks'] == 1
    assert abs(data['files'][0]['peaks'][0]['center'] - 1.8) < 0.03


def test_summary_csv_well_formed(client) -> None:
    payload = _upload_payload(SPACE_DAT.encode(), 'sample_T300K.dat')
    response = client.post('/api/analyze', data=payload,
                           content_type='multipart/form-data')
    csv_text = response.get_json()['summary_csv']
    lines = csv_text.strip().splitlines()
    assert lines[0].startswith('filename,temperature_K')
    assert len(lines) == 2  # header + one peak row
