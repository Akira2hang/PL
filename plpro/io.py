"""File parsing and format auto-detection for PL spectra.

The parser never guesses delimiters/decimals by character heuristics.  Instead
it enumerates candidate ``(delimiter, decimal)`` configurations, parses every
line under each, and scores the result: a good configuration yields many
consistent rows whose first column is monotonic (the fingerprint of a
spectrum).  The winning configuration then drives header/comment exclusion,
x-unit detection, and temperature extraction from the filename.

All parsed spectra are returned with ``x`` sorted ascending, because unit
conversions (eV <-> nm) flip the direction of the axis and downstream peak
finding must be direction-agnostic.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from plpro.models import Dialect, Spectrum

# Energy<->wavelength conversion constant: h*c in eV*nm.
_HC_NM_EV = 1239.841984
# Number of cm^-1 per eV (1 / (h*c) in cgs units, 8065.544).
_CM_PER_EV = 8065.544

# Candidate (delimiter, decimal) configurations, most explicit first.
_CANDIDATE_CONFIGS: Sequence[tuple[str, str]] = [
    ('\t', '.'),
    (',', '.'),
    (';', ','),
    (';', '.'),
    (' ', '.'),
    (' ', ','),
    ('\t', ','),
]
# Tie-break preference between equally-scoring delimiters.
_DELIMITER_PREFERENCE = {'\t': 0, ',': 1, ';': 2, ' ': 3}

# Regexes for temperature in filenames, highest precedence first.
_TEMPERATURE_PATTERNS: Sequence[re.Pattern[str]] = [
    re.compile(r'T?\s*(\d{2,4})\s*K\b'),  # 300K / T300K / 300 K
    re.compile(r'T\s*(\d{2,4})\b'),  # T300 / T80
    re.compile(r'@\s*(\d{2,4})\b'),  # @300
]
_TEMPERATURE_HEADER_PATTERN = re.compile(r'Temperature\s*[:= ]*\s*(\d+)')

_UNIT_HEADER_ORDER: Sequence[tuple[str, re.Pattern[str]]] = [
    ('meV', re.compile(r'\bmeV\b')),
    ('cm-1', re.compile(r'\bcm[\s-]?[-⁻]?1\b|wavenumber', re.IGNORECASE)),
    ('eV', re.compile(r'\beV\b')),
    ('nm', re.compile(r'\bnm\b|wavelength', re.IGNORECASE)),
]

_UNITS = ('nm', 'eV', 'meV', 'cm-1')


class ParseError(ValueError):
    """Raised when a spectrum file cannot be parsed unambiguously."""


# --------------------------------------------------------------------------- #
# Text decoding
# --------------------------------------------------------------------------- #
def decode_bytes(raw: bytes) -> str:
    """Decodes raw file bytes, falling back through common encodings.

    Tries ``utf-8-sig`` (handles a BOM), then ``utf-8``, then ``latin-1``
    (which never fails).  CRLF line endings survive via universal newlines.

    Args:
        raw: File bytes.

    Returns:
        Decoded text with ``\\r\\n`` normalized to ``\\n``.
    """
    for encoding in ('utf-8-sig', 'utf-8', 'latin-1'):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    # latin-1 never raises, so this line is unreachable in practice.
    return raw.decode('latin-1')  # pragma: no cover


def _split_fields(line: str, delimiter: str) -> list[str]:
    """Splits one line into fields under the candidate delimiter."""
    if delimiter == ' ':
        return line.split()
    return line.split(delimiter)


def _parse_float(field: str, decimal: str) -> float | None:
    """Parses a single field as float, honouring the decimal marker."""
    token = field.strip()
    if decimal == ',':
        token = token.replace(',', '.')
    try:
        return float(token)
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
# Dialect sniffing
# --------------------------------------------------------------------------- #
def _score_config(lines: Sequence[str], delimiter: str,
                  decimal: str) -> tuple[float, float, int]:
    """Scores one (delimiter, decimal) configuration.

    Returns ``(data_frac, mono_frac, main_count)`` where ``data_frac`` is the
    fraction of non-empty lines that parse to a consistent number of numeric
    columns, ``mono_frac`` is the fraction of adjacent data rows whose first
    column is non-decreasing, and ``main_count`` is the most common column
    count.  A configuration is only usable if ``data_frac`` is high enough.
    """
    parsed_rows: list[list[float]] = []
    for line in lines:
        nums = [
            value for value in (
                _parse_float(field, decimal)
                for field in _split_fields(line, delimiter)
            ) if value is not None
        ]
        if len(nums) >= 2:
            parsed_rows.append(nums)
    if not parsed_rows:
        return 0.0, 0.0, 0

    counts = Counter(len(row) for row in parsed_rows)
    main_count, _ = counts.most_common(1)[0]
    consistent = [row for row in parsed_rows if len(row) == main_count]
    data_frac = len(consistent) / len(lines)

    xs = [row[0] for row in consistent]
    if len(xs) < 2:
        return data_frac, 0.0, main_count
    monotonic = sum(
        1 for i in range(1, len(xs)) if xs[i] >= xs[i - 1])
    mono_frac = monotonic / (len(xs) - 1)
    return data_frac, mono_frac, main_count


def _decimal_evidence(lines: Sequence[str], delimiter: str,
                      decimal: str) -> int:
    """Counts candidate data fields that contain the decimal marker.

    A field like ``"1.8"`` is evidence that ``.`` is the decimal separator;
    ``"1,8"`` is evidence for ``,``.  This breaks the tie between a file that
    genuinely uses ``.`` and a hypothetical parse of the same file where every
    digit-run is read as a separate column under the ``,`` decimal.
    """
    evidence = 0
    for line in lines:
        fields = _split_fields(line, delimiter)
        if len(fields) >= 2:
            evidence += sum(decimal in field.strip() for field in fields)
    return evidence


def sniff_dialect(text: str) -> Dialect:
    """Selects the best (delimiter, decimal) configuration for ``text``.

    Args:
        text: The decoded file content.

    Returns:
        A Dialect describing the winning configuration.

    Raises:
        ParseError: If no configuration yields enough data rows, or two
            configurations are indistinguishable.
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ParseError('File contains no non-empty lines.')

    scored: list[tuple[tuple[float, float, int], int, str, str]] = []
    for delimiter, decimal in _CANDIDATE_CONFIGS:
        data_frac, mono_frac, main_count = _score_config(
            lines, delimiter, decimal)
        if data_frac >= 0.5 and main_count >= 2:
            evidence = _decimal_evidence(lines, delimiter, decimal)
            scored.append(((data_frac, mono_frac, main_count), evidence,
                           delimiter, decimal))

    if not scored:
        raise ParseError(
            'Could not identify numeric columns; expected at least two '
            'columns of numbers in most rows.')

    scored.sort(key=lambda item: (
        -item[0][0], -item[0][1], -item[1],
        _DELIMITER_PREFERENCE.get(item[2], 99)))
    (best_frac, best_mono, main_count), best_evidence, best_delim, \
        best_decimal = scored[0]

    # Refuse to guess only when the ambiguity is about the decimal marker for
    # the same delimiter (delimiter ties are resolved by preference above).
    for (data_frac, mono_frac, _), evidence, delimiter, decimal in scored[1:]:
        tied_data = abs(data_frac - best_frac) < 1e-9
        tied_mono = abs(mono_frac - best_mono) < 1e-9
        tied_decimal = evidence == best_evidence
        if delimiter == best_delim and tied_data and tied_mono \
                and tied_decimal:
            raise ParseError(
                f'Ambiguous file format: cannot tell whether decimal '
                f'{best_decimal!r} or {decimal!r} is used. Rename the file '
                f'or pre-convert to a single decimal marker.')

    return Dialect(delimiter=best_delim, decimal=best_decimal)


# --------------------------------------------------------------------------- #
# Unit and temperature detection
# --------------------------------------------------------------------------- #
def detect_xunit(header_text: str, x_values: NDArray) -> str:
    """Detects the x-axis unit from the header, then by value range.

    Args:
        header_text: Concatenated non-data lines (may be empty).
        x_values: First numeric column (unconverted).

    Returns:
        One of ``'nm'``, ``'eV'``, ``'meV'``, ``'cm-1'``.
    """
    for unit, pattern in _UNIT_HEADER_ORDER:
        if pattern.search(header_text):
            return unit

    if x_values.size == 0:
        return 'nm'
    rmax = float(np.max(x_values))
    if 0.0 < rmax <= 0.4:
        return 'meV'
    if rmax <= 10.0:
        return 'eV'
    if rmax <= 3000.0:
        return 'nm'
    return 'cm-1'


def convert_x(x: NDArray, from_unit: str, to_unit: str) -> NDArray:
    """Converts an x array between supported units.

    Args:
        x: Values in ``from_unit``.
        from_unit: Source unit (one of ``_UNITS``).
        to_unit: Target unit (one of ``_UNITS``).

    Returns:
        ``x`` converted to ``to_unit``.

    Raises:
        ValueError: If either unit is unknown.
    """
    for unit in (from_unit, to_unit):
        if unit not in _UNITS:
            raise ValueError(
                f'Unknown x unit {unit!r}; expected one of {_UNITS}.')
    if from_unit == to_unit:
        return np.asarray(x, dtype=np.float64)

    # Convert source to eV first.
    if from_unit == 'nm':
        ev = _HC_NM_EV / x
    elif from_unit == 'cm-1':
        ev = x / _CM_PER_EV
    else:  # eV or meV
        ev = np.asarray(x, dtype=np.float64)
        if from_unit == 'meV':
            ev = ev / 1000.0

    if to_unit == 'nm':
        return _HC_NM_EV / ev
    if to_unit == 'cm-1':
        return ev * _CM_PER_EV
    if to_unit == 'meV':
        return ev * 1000.0
    return ev


def parse_temperature(filename: str, header_text: str = '') -> float | None:
    """Extracts a sample temperature in kelvin.

    Checks the header for ``Temperature: <n>``, then the filename with the
    precedence order ``300K``/``T300K`` > ``T300`` > ``@300``.  The 2-4 digit
    requirement keeps a year in ``PL_2024_sample.dat`` from being read as a
    temperature.

    Args:
        filename: File name or path.
        header_text: Optional header text to scan.

    Returns:
        Temperature in kelvin, or ``None`` if none was found.
    """
    match = _TEMPERATURE_HEADER_PATTERN.search(header_text)
    if match:
        return float(match.group(1))

    for pattern in _TEMPERATURE_PATTERNS:
        match = pattern.search(filename)
        if match:
            return float(match.group(1))
    return None


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def _split_data(text: str, dialect: Dialect
                ) -> tuple[list[list[float]], list[str]]:
    """Partitions lines into data rows and header lines under ``dialect``."""
    data_rows: list[list[float]] = []
    header_lines: list[str] = []
    counts: Counter[int] = Counter()
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        nums = [
            value for value in (
                _parse_float(field, dialect.decimal)
                for field in _split_fields(line, dialect.delimiter)
            ) if value is not None
        ]
        if len(nums) >= 2:
            data_rows.append(nums)
            counts[len(nums)] += 1
        else:
            header_lines.append(line)

    if not counts:
        raise ParseError(
            f'No data rows found in file (delimiter {dialect.delimiter!r}).')
    main_count = counts.most_common(1)[0][0]
    consistent = [row for row in data_rows if len(row) == main_count]
    if len(consistent) < max(2, len(data_rows) // 2):
        raise ParseError(
            f'Row column counts are inconsistent in this file '
            f'(delimiter {dialect.delimiter!r}).')
    return consistent, header_lines


def read_spectrum(path: str | Path, xunit: str | None = None,
                  temperature: float | None = None) -> Spectrum:
    """Parses one PL spectrum file.

    Args:
        path: Path to the spectrum file.
        xunit: Force a target x-axis unit ('nm', 'eV', 'meV', 'cm-1').
            Defaults to the detected unit.
        temperature: Override the sample temperature in kelvin.

    Returns:
        A Spectrum with ``x`` sorted ascending.

    Raises:
        ParseError: If the file cannot be parsed unambiguously.
        FileNotFoundError: If ``path`` does not exist.
    """
    file_path = Path(path)
    try:
        raw = file_path.read_bytes()
    except FileNotFoundError:
        raise
    text = decode_bytes(raw)
    return read_spectrum_text(text, name=file_path.stem, path=file_path,
                              xunit=xunit, temperature=temperature)


def read_spectrum_text(text: str, name: str, path: str | Path | None = None,
                       xunit: str | None = None,
                       temperature: float | None = None) -> Spectrum:
    """Parses spectrum text already in memory (webapp uploads, tests).

    Args:
        text: Decoded file content.
        name: Spectrum name used in figure titles and output names.
        path: Optional source path for provenance.
        xunit: Force a target x-axis unit; defaults to the detected unit.
        temperature: Override the sample temperature in kelvin.

    Returns:
        A Spectrum with ``x`` sorted ascending.

    Raises:
        ParseError: If the text cannot be parsed unambiguously.
    """
    dialect = sniff_dialect(text)
    data_rows, header_lines = _split_data(text, dialect)
    header_text = '\n'.join(header_lines)

    # Transposed layout: the first data row carrying more numeric cells than
    # the rest is an x header row; treat it as a header (documented v1 limit).
    main_count = max(len(row) for row in data_rows)
    if len(data_rows) > 1 and len(data_rows[0]) > main_count and \
            all(len(row) <= main_count for row in data_rows[1:]):
        dialect.transposed = True
        header_text = (' '.join(str(v) for v in data_rows[0]) + '\n'
                       + header_text)
        data_rows = data_rows[1:]

    x = np.asarray([row[0] for row in data_rows], dtype=np.float64)
    y = np.asarray([row[1] for row in data_rows], dtype=np.float64)
    if x.size == 0 or y.size == 0:
        raise ParseError(f'No data rows after parsing: {name}.')

    detected_unit = detect_xunit(header_text, x)
    target_unit = xunit or detected_unit
    if target_unit not in _UNITS:
        raise ValueError(
            f'Unknown target xunit {target_unit!r}; expected one of {_UNITS}.')
    x = convert_x(x, detected_unit, target_unit)

    # Always sort ascending so peak finding is direction-agnostic.
    order = np.argsort(x)
    x = x[order]
    y = y[order]

    if temperature is None:
        temperature = parse_temperature(name, header_text)
    dialect.has_units_in_header = any(
        pattern.search(header_text)
        for _, pattern in _UNIT_HEADER_ORDER)
    dialect.has_temp_in_header = bool(
        _TEMPERATURE_HEADER_PATTERN.search(header_text))
    dialect.skiprows = _count_leading_header_lines(text, dialect)

    return Spectrum(
        name=name,
        path=Path(path) if path is not None else Path(name),
        x=x,
        y=y,
        xunit=target_unit,
        temperature=temperature,
        dialect=dialect,
    )


def _count_leading_header_lines(text: str, dialect: Dialect) -> int:
    """Counts header lines that precede the first data row."""
    skip = 0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            skip += 1
            continue
        nums = [
            value for value in (
                _parse_float(field, dialect.decimal)
                for field in _split_fields(line, dialect.delimiter)
            ) if value is not None
        ]
        if len(nums) >= 2:
            break
        skip += 1
    return skip
