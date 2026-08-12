"""Tests for format auto-detection, units and temperature parsing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from plpro import io

from tests.make_sample_data import (make_comma_csv, make_ev_no_temp,
                                    make_semicolon_eu, make_space_dat)


@pytest.fixture()
def fixtures(tmp_path: Path) -> Path:
    make_space_dat(tmp_path / 'sample_T300K.dat')
    make_comma_csv(tmp_path / 'sample_T300.csv')
    make_semicolon_eu(tmp_path / 'sample_@80K.txt')
    make_ev_no_temp(tmp_path / 'sample_ev.dat')
    return tmp_path


def test_space_dat_dialect(fixtures: Path) -> None:
    spectrum = io.read_spectrum(fixtures / 'sample_T300K.dat')
    assert spectrum.dialect.delimiter == ' '
    assert spectrum.dialect.decimal == '.'
    assert spectrum.xunit == 'nm'
    assert spectrum.temperature == 300.0
    assert spectrum.x[0] < spectrum.x[-1]  # ascending
    assert spectrum.x.size == 900


def test_comma_csv_dialect(fixtures: Path) -> None:
    spectrum = io.read_spectrum(fixtures / 'sample_T300.csv')
    assert spectrum.dialect.delimiter == ','
    assert spectrum.xunit == 'nm'
    assert spectrum.temperature == 300.0  # from T300 in the filename
    assert spectrum.dialect.has_units_in_header
    assert spectrum.dialect.has_temp_in_header


def test_european_comma_decimal(fixtures: Path) -> None:
    spectrum = io.read_spectrum(fixtures / 'sample_@80K.txt')
    assert spectrum.dialect.delimiter == ';'
    assert spectrum.dialect.decimal == ','
    assert spectrum.xunit == 'eV'
    assert spectrum.temperature == 80.0
    # Values were written as e.g. "1.8000" then swapped to "1,8000"; the
    # parser must recover the original float values.
    assert np.all(np.diff(spectrum.x) > 0)
    assert 1.0 <= spectrum.x.min() <= 1.05


def test_ev_no_temperature(fixtures: Path) -> None:
    spectrum = io.read_spectrum(fixtures / 'sample_ev.dat')
    assert spectrum.xunit == 'eV'
    assert spectrum.temperature is None


def test_ev_to_nm_conversion(fixtures: Path) -> None:
    spectrum = io.read_spectrum(fixtures / 'sample_@80K.txt', xunit='nm')
    assert spectrum.xunit == 'nm'
    # 2.4 eV <-> ~516.6 nm; after conversion x must still be ascending.
    nm_24 = io.convert_x(np.array([2.4]), 'eV', 'nm')[0]
    assert abs(nm_24 - 1239.841984 / 2.4) < 1e-9
    assert np.all(np.diff(spectrum.x) > 0)


def test_convert_x_roundtrip() -> None:
    nm = np.array([500.0, 600.0, 700.0])
    ev = io.convert_x(nm, 'nm', 'eV')
    back = io.convert_x(ev, 'eV', 'nm')
    assert np.allclose(back, nm, rtol=1e-9)
    mev = io.convert_x(ev, 'eV', 'meV')
    assert np.allclose(mev, ev * 1000.0)


def test_temperature_patterns() -> None:
    assert io.parse_temperature('sample_T300K.dat') == 300.0
    assert io.parse_temperature('sample_300 K.dat') == 300.0
    assert io.parse_temperature('sample_T80.dat') == 80.0
    assert io.parse_temperature('sample_@120K.dat') == 120.0
    # A year in the name must NOT be treated as a temperature.
    assert io.parse_temperature('PL_2024_sample.dat') is None


def test_temperature_from_header() -> None:
    assert io.parse_temperature('random.dat', 'Temperature: 77') == 77.0
    assert io.parse_temperature('random.dat', 'T = 5 K') is None


def test_single_column_raises(tmp_path: Path) -> None:
    path = tmp_path / 'single_col.dat'
    path.write_text('1.0\n2.0\n3.0\n')
    with pytest.raises(io.ParseError):
        io.read_spectrum(path)
