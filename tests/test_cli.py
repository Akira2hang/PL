"""Tests for the batch CLI driver."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import pytest

from plpro import cli
from plpro.report import SUMMARY_HEADER

from tests.make_sample_data import make_sample_directory


def test_cli_batch(sample_dir: Path, tmp_path: Path) -> None:
    output_dir = tmp_path / 'out'
    exit_code = cli.main([str(sample_dir), '-o', str(output_dir)])
    assert exit_code == 0

    summary = output_dir / 'summary.csv'
    assert summary.exists()
    with summary.open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows, 'summary.csv must have at least one peak row'
    assert set(SUMMARY_HEADER) <= set(rows[0].keys())
    # One row per peak across all processed files.
    assert len(rows) >= 3 + 2 + 2 + 1

    # Figures were written.
    assert (output_dir / 'overlay.png').exists()
    baseline_figs = list(output_dir.glob('*_baseline.png'))
    fit_figs = list(output_dir.glob('*_fit.png'))
    assert baseline_figs and fit_figs

    assert output_dir / 'errors.csv'
    with (output_dir / 'errors.csv').open() as handle:
        error_rows = list(csv.reader(handle))
    assert len(error_rows) == 1  # header only, no failures


def test_cli_handles_missing_dir(tmp_path: Path) -> None:
    exit_code = cli.main([str(tmp_path / 'does_not_exist'),
                          '-o', str(tmp_path / 'out')])
    assert exit_code == 1


def test_cli_handles_empty_dir(tmp_path: Path) -> None:
    empty_dir = tmp_path / 'empty'
    empty_dir.mkdir()
    exit_code = cli.main([str(empty_dir), '-o', str(tmp_path / 'out')])
    assert exit_code == 1


def test_module_entry_point(sample_dir: Path, tmp_path: Path) -> None:
    """python -m plpro must work as documented."""
    output_dir = tmp_path / 'out'
    result = subprocess.run(
        [sys.executable, '-m', 'plpro', str(sample_dir),
         '-o', str(output_dir)],
        capture_output=True, text=True, check=False,
        env={'PYTHONPATH': str(Path(__file__).resolve().parents[1])})
    assert result.returncode == 0, result.stderr
    assert (output_dir / 'summary.csv').exists()


@pytest.fixture()
def sample_dir(tmp_path: Path) -> Path:
    return make_sample_directory(tmp_path)
