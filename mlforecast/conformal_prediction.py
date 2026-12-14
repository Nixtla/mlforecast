__all__ = [
    "ErrorScaling",
    "PredictionIntervals",
    "Recalibration",
    "ScaleAlignment",
    "TransferMethod",
]

from dataclasses import dataclass
from typing import Any, ClassVar, Dict, List, Literal, Optional, Sequence, Tuple, Union

import coreforecast.scalers as core_scalers
import narwhals as nw
import numpy as np
import utilsforecast.processing as ufp
from coreforecast.grouped_array import GroupedArray as CoreGroupedArray
from utilsforecast.compat import DFType

from ._common.intervals import (
    ConformalMethod,
    PredictionIntervals,
    _sorted_levels,
    conformal_quantile,
    model_cols,
)
from ._warnings import _warn


def _check_min(obj: Any, field: str, minimum: int) -> None:
    value = getattr(obj, field)
    if value is not None and value < minimum:
        raise ValueError(
            f"{type(obj).__name__}.{field} must be >= {minimum}, got {value}"
        )


@dataclass
class Recalibration:
    """Transfer method that computes the conformity scores from a backtest of the trained models on the transferred series.

    Args:
        h (int, optional): Forecast horizon of the backtest windows. Defaults to the ``h`` of ``PredictionIntervals``. Required if the model was fit without prediction intervals.
        n_windows (int, optional): Number of backtest windows, at least 2. Defaults to the ``n_windows`` of ``PredictionIntervals``, or 2 if the model was fit without them.
        step_size (int): Step size between the backtest windows. Defaults to 1.
    """

    h: Optional[int] = None
    n_windows: Optional[int] = None
    step_size: int = 1

    def __post_init__(self) -> None:
        _check_min(self, "h", 1)
        _check_min(self, "n_windows", 2)
        _check_min(self, "step_size", 1)


@dataclass
class ErrorScaling:
    """Transfer method that scales the training conformity scores by the ratio of the backtest errors on the transferred series to the training errors.

    Requires prediction intervals at fit. The backtest uses the ``h`` of ``PredictionIntervals``.

    Args:
        n_windows (int, optional): Number of backtest windows. Defaults to the ``n_windows`` of ``PredictionIntervals``.
        step_size (int): Step size between the backtest windows. Defaults to 1.
    """

    n_windows: Optional[int] = None
    step_size: int = 1

    def __post_init__(self) -> None:
        _check_min(self, "n_windows", 1)
        _check_min(self, "step_size", 1)


@dataclass
class ScaleAlignment:
    """Transfer method that scales the training conformity scores by the ratio of each transferred series' scale to the training series' scale.

    Requires prediction intervals at fit.

    Args:
        scale_estimator (str): Per-series scale estimator, ``'mad'`` or ``'std'``. Defaults to 'mad'.
    """

    scale_estimator: Literal["mad", "std"] = "mad"

    def __post_init__(self) -> None:
        if self.scale_estimator not in ("mad", "std"):
            raise ValueError(
                "ScaleAlignment.scale_estimator must be 'mad' or 'std', "
                f"got '{self.scale_estimator}'"
            )


TransferMethod = Union[Recalibration, ErrorScaling, ScaleAlignment]


def _raw_series_scales(
    df: DFType,
    id_col: str,
    time_col: str,
    target_col: str,
    methods: Sequence[str],
) -> Dict[str, Dict]:
    """MAD(Δy) and/or std(Δy) per series, before the floor of `_floor_series_scales`."""
    # process_df casts non-float targets to float32
    df = (
        nw.from_native(df, eager_only=True)
        .select(id_col, time_col, nw.col(target_col).cast(nw.Float64))
        .to_native()
    )
    uids, _, data, indptr, _ = ufp.process_df(df, id_col, time_col, target_col)
    y = data[:, 0]
    dy = core_scalers.Difference(1).fit_transform(CoreGroupedArray(y, indptr))
    dy_ga = CoreGroupedArray(dy, indptr)
    n_dy = np.diff(indptr) - 1
    single = np.abs(y[indptr[:-1]])
    raw = {}
    if "mad" in methods:
        mad = core_scalers.LocalRobustScaler("mad").fit(dy_ga).stats_[:, 1]
        raw["mad"] = np.where(n_dy == 0, single, mad)
    if "std" in methods:
        # coreforecast's std has ddof=0
        std = core_scalers.LocalStandardScaler().fit(dy_ga).stats_[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            std = std * np.sqrt(n_dy / (n_dy - 1))
        first_dy = np.abs(dy[np.minimum(indptr[:-1] + 1, y.size - 1)])
        raw["std"] = np.select([n_dy == 0, n_dy == 1], [single, first_dy], std)
    uid_list = uids.to_list()
    return {m: dict(zip(uid_list, v.tolist())) for m, v in raw.items()}


def _floor_series_scales(raw: Dict, floor_factor: float, kind: str = "Series") -> Dict:
    vals = np.array(list(raw.values()), dtype=float)
    global_median = float(np.median(vals)) if len(vals) > 0 else 1.0
    floor = max(floor_factor * global_median, 1e-8)
    floored: Dict = {}
    for uid, v in raw.items():
        effective = max(v, floor)
        if effective > v:
            _warn(
                f"{kind} '{uid}' has near-zero scale estimate ({v:.2e}); "
                f"applying floor {floor:.2e}. Check for flat or constant series."
            )
        floored[uid] = effective
    return floored


@dataclass
class Calibration:
    """Signed residuals of the training series, computed at fit."""

    residuals: Dict[str, np.ndarray]  # model -> (n_series, n_windows, h), y - ŷ
    uids: List[Any]  # ids of the series, in the order of the residuals
    method: ConformalMethod
    source_scales: Dict[str, Dict]  # estimator -> uid -> raw scale

    @property
    def n_windows(self) -> int:
        return next(iter(self.residuals.values())).shape[1]

    @property
    def h(self) -> int:
        return next(iter(self.residuals.values())).shape[-1]


@dataclass(frozen=True)
class _SignedSplit:
    """Separate lower and upper conformal quantiles of the signed residuals, so that
    a biased model shifts the interval rather than merely widening it."""

    name: ClassVar[str] = "signed"

    def bounds(
        self, mean: np.ndarray, residuals: np.ndarray, quantiles: np.ndarray
    ) -> np.ndarray:
        return mean + conformal_quantile(
            residuals, quantiles, upper=quantiles >= 0.5, axis=1
        )


@dataclass
class TransferResult:
    """Calibration adapted to the series passed to ``MLForecast.transfer``."""

    residuals: Dict[str, np.ndarray]  # model -> (..., h), pooled over every series
    method: ConformalMethod
    target_scales: Optional[Dict[str, float]] = None  # uid -> sigma_tgt

    @property
    def h(self) -> int:
        return next(iter(self.residuals.values())).shape[-1]

    @property
    def signed(self) -> bool:
        return isinstance(self.method, _SignedSplit)


@dataclass
class TransferState:
    """Adaptation to `df` of the transfer method chosen in ``MLForecast.transfer``."""

    result: Optional[TransferResult] = None


def _signed_residuals(
    results: DFType, model_names: List[str], target_col: str
) -> Dict[str, np.ndarray]:
    y = results[target_col].to_numpy()
    return {m: y - results[m].to_numpy() for m in model_names}


def _residuals_by_series(
    cv_results: DFType,
    model_names: List[str],
    id_col: str,
    target_col: str,
    n_windows: int,
    h: int,
) -> Tuple[List[Any], Dict[str, np.ndarray]]:
    """Ids of the series and residuals of each model, (n_series, n_windows, h).

    The rows of `cv_results` are sorted by window, then series, then time."""
    n_rows = len(cv_results)
    n_series = n_rows // (n_windows * h)
    # fit checks that every step of h is forecast
    assert n_series * n_windows * h == n_rows
    ids = nw.from_native(cv_results[id_col], series_only=True)
    uids = ids[: n_series * h].gather_every(h).to_list()
    residuals = {
        m: np.ascontiguousarray(r.reshape(n_windows, n_series, h).transpose(1, 0, 2))
        for m, r in _signed_residuals(cv_results, model_names, target_col).items()
    }
    return uids, residuals


def _offsets(
    method: ConformalMethod,
    residuals: np.ndarray,
    quantiles: np.ndarray,
    n_steps: int,
) -> np.ndarray:
    """Bounds around a zero mean, (n_q, n_series, n_steps), or (n_q, n_series, 1)
    if calibrated with h=1, to be broadcast over the steps. The bounds move with the mean."""
    if residuals.shape[-1] != 1:
        residuals = residuals[..., :n_steps]
    zero = np.zeros(residuals.shape[::2], dtype=residuals.dtype)
    return method.bounds(zero, residuals, quantiles)


def _add_mean(offsets: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """offsets + mean, in place when the result has the shape and dtype of `offsets`."""
    if offsets.shape == np.broadcast_shapes(
        offsets.shape, mean.shape
    ) and offsets.dtype == np.result_type(offsets, mean):
        offsets += mean
        return offsets
    return offsets + mean


def _assign_bounds(
    fcst_df: DFType,
    model: str,
    level: Sequence[Union[int, float]],
    bounds: np.ndarray,
) -> DFType:
    """Adds the interval columns of `model` from its bounds, (n_q, n_series, h)."""
    cols = model_cols(model, level=level)[1:]
    return ufp.assign_columns(fcst_df, cols, bounds.reshape(len(cols), -1).T)


def _warn_biased(offsets: np.ndarray, level: Sequence[Union[int, float]]) -> None:
    """Warns about the levels whose interval excludes the point forecast at every step."""
    levels = _sorted_levels(level)
    n = len(levels)
    for i, lv in enumerate(levels):
        if np.all(offsets[n + i] < 0):
            _warn(
                f"Recalibration level={lv}: upper quantile is negative across "
                "all horizon steps — interval lies entirely below point forecasts. "
                "The transferred model systematically over-predicts on the target domain."
            )
        elif np.all(offsets[n - 1 - i] > 0):
            _warn(
                f"Recalibration level={lv}: lower quantile is positive across "
                "all horizon steps — interval lies entirely above point forecasts. "
                "The transferred model systematically under-predicts on the target domain."
            )


def _robust_scale_ratio(src: np.ndarray, tgt: np.ndarray) -> float:
    """IQR(|tgt_errors|) / IQR(|src_errors|) with std and constant fallbacks."""
    q25_src, q75_src = np.percentile(np.abs(src), [25, 75])
    q25_tgt, q75_tgt = np.percentile(np.abs(tgt), [25, 75])
    iqr_src = float(q75_src - q25_src)
    iqr_tgt = float(q75_tgt - q25_tgt)
    if iqr_src >= 1e-10 and iqr_tgt >= 1e-10:
        return iqr_tgt / iqr_src
    # Fallback 1: std ratio
    std_src = float(np.std(src)) if len(src) > 1 else 0.0
    std_tgt = float(np.std(tgt)) if len(tgt) > 1 else 0.0
    if std_src >= 1e-10:
        _warn(
            "IQR of residuals near zero; falling back to std ratio for scale estimation."
        )
        return std_tgt / max(std_src, 1e-10)
    # Fallback 2: constant
    _warn("Both IQR and std of residuals near zero; scale ratio defaulting to 1.0.")
    return 1.0
