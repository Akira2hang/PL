"""Signal preprocessing: smoothing and normalization.

The heavier baseline logic lives in :mod:`plpro.baseline`; this module holds
the small utilities used between baseline subtraction and peak fitting.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.signal import savgol_filter

_NORMALIZATION_MODES = ('none', 'peak', 'area')


def smooth(y: NDArray, window_length: int = 9, polyorder: int = 3) -> NDArray:
    """Applies a Savitzky-Golay smoother.

    Args:
        y: Signal, shape (n,).
        window_length: Must be odd and <= ``n``; larger smooths more.
        polyorder: Polynomial order, must be < ``window_length``.

    Returns:
        Smoothed signal, shape (n,).

    Raises:
        ValueError: If the window parameters are incompatible.
    """
    values = np.asarray(y, dtype=np.float64)
    if values.size < window_length:
        window_length = values.size if values.size % 2 == 1 else values.size - 1
    if window_length < 3 or polyorder >= window_length:
        raise ValueError(
            f'Invalid Savitzky-Golay window: window_length={window_length}, '
            f'polyorder={polyorder} (need 3 <= window, polyorder < window).')
    return savgol_filter(values, window_length, polyorder)


def normalize(y: NDArray, mode: str = 'peak') -> NDArray:
    """Normalizes a baseline-corrected signal.

    Args:
        y: Signal, shape (n,).
        mode: ``'peak'`` divides by the max, ``'area'`` divides by the
            trapezoid integral, ``'none'`` returns ``y`` unchanged.

    Returns:
        Normalized signal, shape (n,).

    Raises:
        ValueError: If ``mode`` is unknown or the signal has zero range.
    """
    values = np.asarray(y, dtype=np.float64)
    if mode not in _NORMALIZATION_MODES:
        raise ValueError(
            f'Unknown normalization mode {mode!r}; '
            f"expected one of {_NORMALIZATION_MODES}.")
    if mode == 'none':
        return values

    if mode == 'peak':
        scale = float(np.max(values))
    else:  # 'area'
        scale = float(np.trapezoid(values)) if hasattr(np, 'trapezoid') \
            else float(np.trapz(values))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(
            f'Cannot normalize: signal scale is {scale}. Is the spectrum '
            f'empty or fully below the baseline?')
    return values / scale
