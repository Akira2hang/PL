"""End-to-end tests through the public analyze_file entry point."""

from __future__ import annotations

from pathlib import Path

import pytest

from plpro import AnalyzeConfig, analyze_file

from tests.make_sample_data import make_sample_directory


@pytest.fixture()
def sample_dir(tmp_path: Path) -> Path:
    return make_sample_directory(tmp_path)


def test_pipeline_recovers_peaks(sample_dir: Path) -> None:
    result = analyze_file(sample_dir / 'sample_T300K.dat')
    assert result.spectrum.temperature == 300.0
    assert result.baseline is not None
    assert result.corrected is not None
    assert result.fit is not None
    peaks = sorted(peak.center for peak in result.fit.peaks)
    assert len(peaks) == 3
    for truth, recovered in zip([520.0, 610.0, 720.0], peaks):
        assert abs(recovered - truth) < 2.0
    assert all(
        peak.center == sorted(peak.center for peak in result.fit.peaks)[i]
        for i, peak in enumerate(result.fit.peaks))  # sorted by center


def test_pipeline_npeaks_auto(sample_dir: Path) -> None:
    result = analyze_file(sample_dir / 'sample_T300K.dat',
                          AnalyzeConfig(npeaks='auto'))
    assert len(result.fit.peaks) == 3


def test_pipeline_npeaks_two(sample_dir: Path) -> None:
    result = analyze_file(sample_dir / 'sample_T300K.dat',
                          AnalyzeConfig(npeaks=2))
    assert len(result.fit.peaks) == 2


def test_pipeline_no_baseline_no_fit(sample_dir: Path) -> None:
    result = analyze_file(sample_dir / 'sample_T300K.dat',
                          AnalyzeConfig(baseline=False))
    assert result.baseline is None
    assert result.corrected is not None
    assert result.fit is not None


def test_pipeline_european_comma(sample_dir: Path) -> None:
    result = analyze_file(sample_dir / 'sample_@80K.txt')
    assert result.spectrum.xunit == 'eV'
    assert result.spectrum.temperature == 80.0
    assert result.fit is not None
    assert len(result.fit.peaks) == 2


def test_pipeline_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        analyze_file('/nonexistent/spectrum.dat')
