"""Unit tests for the shared CSV report builder."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from plpro import AnalyzeConfig, analyze_file
from plpro.report import SUMMARY_HEADER, summary_csv, summary_rows

from tests.make_sample_data import make_sample_directory


@pytest.fixture()
def sample_dir(tmp_path: Path) -> Path:
    return make_sample_directory(tmp_path)


def _analyzed(sample_dir: Path) -> object:
    return analyze_file(sample_dir / 'sample_T300K.dat')


def test_summary_rows_one_row_per_peak(sample_dir: Path) -> None:
    result = _analyzed(sample_dir)
    rows = summary_rows(result)
    assert len(rows) == len(result.fit.peaks)
    assert set(SUMMARY_HEADER) <= set(rows[0].keys())
    assert rows[0]['filename'] == 'sample_T300K'
    assert rows[0]['temperature_K'] == '300.0'


def test_summary_rows_no_peaks(sample_dir: Path) -> None:
    result = analyze_file(sample_dir / 'sample_ev.dat',
                          AnalyzeConfig(npeaks=0))
    rows = summary_rows(result)
    assert len(rows) == 1  # one row with empty peak fields
    assert rows[0]['center'] == ''


def test_summary_csv_header_and_errors(sample_dir: Path) -> None:
    result = _analyzed(sample_dir)
    text = summary_csv([result], errors=[('broken.txt', 'parse failed')])
    parsed = list(csv.DictReader(text.splitlines()))
    assert list(parsed[0].keys()) == SUMMARY_HEADER
    assert len(parsed) == len(result.fit.peaks) + 1  # peaks + one error row
    assert parsed[-1]['filename'] == 'broken.txt'
    assert 'parse failed' in parsed[-1]['converged']
