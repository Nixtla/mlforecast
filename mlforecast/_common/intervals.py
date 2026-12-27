"""Prediction interval settings, level/quantile helpers and conformal methods."""

__all__ = [
    "ConformalDistribution",
    "ConformalError",
    "ConformalMethod",
    "PredictionIntervals",
    "ResolvedIntervals",
    "conformal_quantile",
    "format_level",
    "format_quantile",
    "interval_quantiles",
    "level_to_quantiles",
    "model_cols",
    "quantiles_to_level",
]

import math
import numbers
from dataclasses import dataclass
from typing import ClassVar, Dict, List, Optional, Protocol, Sequence, Union

import numpy as np


def format_level(level: float) -> Union[int, float]:
    """95.0 -> 95, 99.5 -> 99.5. Rounded to 4 decimals to remove float32 noise."""
    level = round(float(level), 4)
    return int(level) if level.is_integer() else level


def format_quantile(q: float) -> str:
    """0.1 -> '0.1', 0.025 -> '0.025'. Rounded to 6 decimals."""
    return str(round(float(q), 6))


def _sorted_levels(level: Sequence[float]) -> List[Union[int, float]]:
    levels = sorted({format_level(lv) for lv in level})
    if levels and not 0 <= levels[0] <= levels[-1] <= 100:
        raise ValueError(f"level must be in the range [0, 100], got {list(level)}")
    return levels


def level_to_quantiles(level: Sequence[float]) -> np.ndarray:
    """Sorted, unique quantiles: 80 -> [0.1, 0.9]."""
    return np.unique(interval_quantiles(level))


def quantiles_to_level(quantiles: Sequence[float]) -> List[Union[int, float]]:
    """Sorted, unique levels; 0.5 maps to no level."""
    return sorted(
        {format_level(abs(1 - 2 * float(q)) * 100) for q in quantiles if q != 0.5}
    )


def interval_quantiles(level: Sequence[float]) -> np.ndarray:
    """Quantile of each interval column of ``model_cols(model, level=level)``, in that order."""
    alphas = np.array([(100 - lv) / 200 for lv in _sorted_levels(level)])
    return np.concatenate([alphas[::-1], 1 - alphas])


def model_cols(
    model: str,
    *,
    level: Optional[Sequence[float]] = None,
    quantiles: Optional[Sequence[float]] = None,
) -> List[str]:
    """[model, model-lo-<L> (L descending), model-hi-<L> (L ascending), model-ql<q> (q ascending)]"""
    cols = [model]
    if level is not None:
        levels = _sorted_levels(level)
        cols.extend(f"{model}-lo-{lv}" for lv in reversed(levels))
        cols.extend(f"{model}-hi-{lv}" for lv in levels)
    if quantiles is not None:
        cols.extend(f"{model}-ql{format_quantile(q)}" for q in sorted(set(quantiles)))
    return cols


def _conformal_rank(n: int, q: float, upper: bool) -> int:
    # rounding guards against (n + 1) * q landing just off an integer
    pos = round((n + 1) * q, 8)
    k = math.ceil(pos) if upper else math.floor(pos)
    return min(max(k, 1), n)


def conformal_quantile(
    scores: np.ndarray,
    q: Union[float, Sequence[float]],
    *,
    upper: Union[bool, Sequence[bool]],
    axis: int = 0,
) -> np.ndarray:
    """Finite-sample conformal quantile: the ceil((n+1)q)-th smallest score (upper bound)
    or the floor((n+1)q)-th (lower bound), clipped to [1, n]. No interpolation.
    A sequence q adds a leading axis, like np.quantile."""
    scores = np.asarray(scores)
    n = scores.shape[axis]
    if n == 0:
        raise ValueError("Cannot compute a conformal quantile of zero scores")
    qs = np.atleast_1d(q)
    uppers = np.broadcast_to(np.asarray(upper, dtype=bool), qs.shape)
    ranks = [_conformal_rank(n, float(qi), bool(ui)) - 1 for qi, ui in zip(qs, uppers)]
    out = _order_stats(scores, ranks, axis)
    return out[0] if np.ndim(q) == 0 else out


def _order_stats(
    scores: np.ndarray, ranks: Sequence[int], axis: int, overwrite: bool = False
) -> np.ndarray:
    """The 0-based `ranks`-th smallest scores along `axis`, stacked on a leading axis.
    With `overwrite`, partitions `scores` in place instead of a copy."""
    if overwrite:
        scores.partition(np.unique(ranks), axis=axis)
    else:
        scores = np.partition(scores, np.unique(ranks), axis=axis)
    return np.moveaxis(np.take(scores, ranks, axis=axis), axis, 0)


class ConformalMethod(Protocol):
    """Anything that turns calibration residuals into bounds. Strings resolve to the built-ins below.
    A conformalforecast method satisfies this structurally; mlforecast never imports it."""

    @property
    def name(self) -> str: ...

    def bounds(
        self, mean: np.ndarray, residuals: np.ndarray, quantiles: np.ndarray
    ) -> np.ndarray:
        """mean: (n_series, h). residuals: signed y - ŷ, (n_series, n_windows, h).
        quantiles: (n_q,) sorted. Returns (n_q, n_series, h), monotone in q.
        The bounds must move with the mean: bounds(mean + c) == bounds(mean) + c."""
        ...


@dataclass(frozen=True)
class ConformalDistribution:
    """Conformal quantiles of the paths mean ± |residuals|, along windows."""

    name: ClassVar[str] = "conformal_distribution"

    def bounds(
        self, mean: np.ndarray, residuals: np.ndarray, quantiles: np.ndarray
    ) -> np.ndarray:
        # the sorted paths are mean - |r| descending, then mean + |r| ascending,
        # so each rank among the 2n paths is a rank of |r| with a sign
        # at q=0.5 the sign is 0: the mean is the median of the symmetric paths
        n = residuals.shape[1]
        upper = quantiles > 0.5
        ranks = np.array(
            [_conformal_rank(2 * n, float(q), u) for q, u in zip(quantiles, upper)]
        )
        abs_ranks = np.where(upper, ranks - n, n + 1 - ranks) - 1
        margins = _order_stats(np.abs(residuals), abs_ranks, axis=1, overwrite=True)
        out = np.sign(quantiles - 0.5)[:, None, None] * margins
        out += mean
        return out


@dataclass(frozen=True)
class ConformalError:
    """mean ± the conformal quantile of |residuals| at each level, along windows."""

    name: ClassVar[str] = "conformal_error"

    def bounds(
        self, mean: np.ndarray, residuals: np.ndarray, quantiles: np.ndarray
    ) -> np.ndarray:
        # the margin is an upper bound at every level, even below 50
        n = residuals.shape[1]
        ranks = [_conformal_rank(n, abs(2 * float(q) - 1), True) - 1 for q in quantiles]
        margins = _order_stats(np.abs(residuals), ranks, axis=1, overwrite=True)
        # a zero-width interval at level 0
        out = np.sign(quantiles - 0.5)[:, None, None] * margins
        out += mean
        return out


_BUILTINS: Sequence[ConformalMethod] = (ConformalDistribution(), ConformalError())
_METHODS: Dict[str, ConformalMethod] = {m.name: m for m in _BUILTINS}


@dataclass(frozen=True)
class ResolvedIntervals:
    """PredictionIntervals with the horizon, step size and method resolved."""

    n_windows: int
    h: int
    step_size: int
    method: ConformalMethod


@dataclass(frozen=True)
class PredictionIntervals:
    """Settings of the conformal prediction intervals.

    Args:
        n_windows (int): Number of cross validation windows used to compute the conformity scores, at least 2. Defaults to 2.
        h (int, optional): Forecast horizon of each cross validation window. Defaults to None, the horizon known when fitting: the `h` of cross validation, or `max_horizon`/the largest of `horizons` for direct models.
        step_size (int, optional): Step size between the cross validation windows. Defaults to None (equal to `h`).
        method (str or conformal method): ``'conformal_distribution'``, ``'conformal_error'``, or any object with a `name` and a `bounds(mean, residuals, quantiles)` method. Defaults to 'conformal_distribution'.
    """

    n_windows: int = 2
    h: Optional[int] = None
    step_size: Optional[int] = None
    method: Union[str, ConformalMethod] = "conformal_distribution"

    def __post_init__(self) -> None:
        if self.n_windows < 2:
            raise ValueError(
                "You need at least two windows to compute conformal intervals"
            )
        for field in ("h", "step_size"):
            value = getattr(self, field)
            if value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, numbers.Integral)
                or value < 1
            ):
                raise ValueError(f"{field} must be a positive integer, got {value!r}")
            object.__setattr__(self, field, int(value))
        if isinstance(self.method, str):
            if self.method not in _METHODS:
                raise ValueError(f"method must be one of {list(_METHODS)}")
        elif isinstance(self.method, type) or not callable(
            getattr(self.method, "bounds", None)
        ):
            raise TypeError(
                "method must be a string or an instance of a class with a "
                f"`bounds(mean, residuals, quantiles)` method, got {self.method!r}"
            )

    def resolve(self, known_h: Optional[int]) -> ResolvedIntervals:
        """h=None takes known_h, the horizon known at fit. If there's none, raises and asks for h."""
        h = self.h if self.h is not None else known_h
        if h is None:
            raise ValueError(
                "The horizon of the prediction intervals is unknown. "
                "Pass it as `PredictionIntervals(h=...)`."
            )
        method = _METHODS[self.method] if isinstance(self.method, str) else self.method
        return ResolvedIntervals(
            n_windows=self.n_windows,
            h=h,
            step_size=self.step_size if self.step_size is not None else h,
            method=method,
        )
