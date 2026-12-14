"""Sample paths of future values from point forecasts and calibration residuals."""

__all__ = ["bootstrap_paths", "conformal_paths"]

from typing import Callable

import numpy as np


def conformal_paths(
    mean: np.ndarray,
    residuals: np.ndarray,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """mean (n_series, h), residuals (n_series, n_windows, h) -> (n_paths, n_series, h).
    Resamples whole residual windows to keep the dependence across horizon steps."""
    n_series, n_windows, h = residuals.shape
    if mean.shape != (n_series, h):
        raise ValueError(
            f"mean must have shape {(n_series, h)} to match the residuals, got {mean.shape}"
        )
    windows = rng.integers(n_windows, size=(n_paths, n_series))
    paths = residuals[np.arange(n_series), windows]
    if paths.dtype != np.result_type(mean, residuals):
        return paths + mean
    paths += mean
    return paths


def bootstrap_paths(
    step: Callable[[np.ndarray], np.ndarray],
    last: np.ndarray,
    residuals: np.ndarray,
    h: int,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Recursive simulation: step(history) -> next mean, plus a resampled one-step residual.

    last: (n_series, k) last values of each series. residuals: (n_series, n_residuals)
    one-step residuals of each series. step takes the history of every path,
    (n_paths, n_series, k + t), and returns the next mean, (n_paths, n_series).
    Returns (n_paths, n_series, h)."""
    n_series, k = last.shape
    if residuals.ndim != 2 or residuals.shape[0] != n_series:
        raise ValueError(
            f"residuals must have shape (n_series, n_residuals) with n_series={n_series}, "
            f"got {residuals.shape}"
        )
    history = np.empty(
        (n_paths, n_series, k + h), dtype=np.result_type(last, residuals)
    )
    history[:, :, :k] = last
    draws = rng.integers(residuals.shape[1], size=(n_paths, n_series, h))
    rows = np.arange(n_series)
    for t in range(h):
        noise = residuals[rows, draws[:, :, t]]
        history[:, :, k + t] = step(history[:, :, : k + t]) + noise
    return history[:, :, k:]
