"""Deterministic synthetic PL spectra for tests and demos.

Each fixture places known Gaussian peaks on a known polynomial background with
known noise, so the pipeline's output can be checked against ground truth.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def _spectrum(x: NDArray, centers: NDArray, amplitudes: NDArray,
              fwhms: NDArray, background_coeffs: NDArray,
              noise_sigma: float, seed: int = 42) -> NDArray:
    """Builds one deterministic spectrum with known peaks."""
    rng = np.random.default_rng(seed)
    background = np.polyval(background_coeffs, x)
    signal = np.zeros_like(x)
    for center, amplitude, fwhm in zip(centers, amplitudes, fwhms):
        sigma = fwhm / (2.0 * float(np.sqrt(2.0 * np.log(2.0))))
        signal += amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2)
    return background + signal + rng.normal(0.0, noise_sigma, x.size)


def make_space_dat(path: Path, seed: int = 42) -> None:
    """Space-delimited ``.dat`` with one comment header and ``300K`` name."""
    x = np.linspace(450.0, 900.0, 900)
    y = _spectrum(
        x,
        centers=np.array([520.0, 610.0, 720.0]),
        amplitudes=np.array([0.8, 1.0, 0.45]),
        fwhms=np.array([22.0, 30.0, 26.0]),
        background_coeffs=np.array([5e-6, -1e-3, 0.6]),
        noise_sigma=0.01,
        seed=seed,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as handle:
        handle.write('# sample PL spectrum (space separated)\n')
        for xv, yv in zip(x, y):
            handle.write(f'{xv:.4f} {yv:.6f}\n')


def make_comma_csv(path: Path, seed: int = 42) -> None:
    """Comma-delimited ``.csv`` with two header lines and ``T300`` name."""
    x = np.linspace(500.0, 800.0, 600)
    y = _spectrum(
        x,
        centers=np.array([560.0, 650.0]),
        amplitudes=np.array([0.9, 0.6]),
        fwhms=np.array([25.0, 20.0]),
        background_coeffs=np.array([3e-6, -2e-3, 0.8]),
        noise_sigma=0.008,
        seed=seed,
    )
    with path.open('w') as handle:
        handle.write('Wavelength (nm),Intensity\n')
        handle.write('Temperature: 300\n')
        for xv, yv in zip(x, y):
            handle.write(f'{xv:.4f},{yv:.6f}\n')


def make_semicolon_eu(path: Path, seed: int = 42) -> None:
    """Semicolon-delimited with European decimal commas and ``@80K`` name."""
    x = np.linspace(1.0, 3.5, 700)  # x in eV
    y = _spectrum(
        x,
        centers=np.array([1.8, 2.4]),
        amplitudes=np.array([1.0, 0.7]),
        fwhms=np.array([0.12, 0.10]),
        background_coeffs=np.array([0.01, -0.02, 0.05]),
        noise_sigma=0.01,
        seed=seed,
    )
    with path.open('w') as handle:
        handle.write('Energy (eV);Intensity\n')
        for xv, yv in zip(x, y):
            # European decimal comma: "1.8000" -> "1,8000".
            handle.write(f'{xv:.4f};{yv:.6f}\n'.replace('.', ','))


def make_ev_no_temp(path: Path, seed: int = 42) -> None:
    """X in eV with no temperature in the filename."""
    x = np.linspace(1.4, 3.2, 500)
    y = _spectrum(
        x,
        centers=np.array([2.1]),
        amplitudes=np.array([1.0]),
        fwhms=np.array([0.08]),
        background_coeffs=np.array([0.005, -0.01, 0.02]),
        noise_sigma=0.005,
        seed=seed,
    )
    with path.open('w') as handle:
        handle.write('x_ev\ty\n')
        for xv, yv in zip(x, y):
            handle.write(f'{xv:.6f}\t{yv:.6f}\n')


def make_sample_directory(base: Path, seed: int = 42) -> Path:
    """Generates the full fixture set into ``base`` and returns its path."""
    sample_dir = base / 'sample_data'
    sample_dir.mkdir(parents=True, exist_ok=True)
    make_space_dat(sample_dir / 'sample_T300K.dat', seed=seed)
    make_comma_csv(sample_dir / 'sample_T300.csv', seed=seed + 1)
    make_semicolon_eu(sample_dir / 'sample_@80K.txt', seed=seed + 2)
    make_ev_no_temp(sample_dir / 'sample_ev.dat', seed=seed + 3)
    return sample_dir
