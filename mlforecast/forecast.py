__all__ = ["MLForecast"]


import copy
import dataclasses
import warnings
import re
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
    get_args,
)

import cloudpickle
import fsspec
import narwhals as nw
import numpy as np
import pandas as pd
import utilsforecast.processing as ufp
from sklearn.base import BaseEstimator, clone
from utilsforecast.compat import DataFrame, DFType, pl, pl_DataFrame, pl_Series

from mlforecast.core import (
    DateFeature,
    Freq,
    Lags,
    LagTransforms,
    Models,
    TargetTransform,
    TimeSeries,
    _get_model_name,
    _name_models,
    _get_dynamic_exog_cols,
    _resolve_static_features,
    _is_int,
    _validate_horizons,
)

from .grouped_array import GroupedArray
from .hooks import Hook, _span, _stage
from ._warnings import _warn

if TYPE_CHECKING:
    from mlforecast.lgb_cv import LightGBMCV
from .data_validation import _validate_no_null_times, validate_df
from .compat import CatBoostRegressor
from .target_transforms import Differences, _BaseGroupedArrayTargetTransform
from .utils import _resolve_num_threads
from .conformal_prediction import (
    Calibration,
    PredictionIntervals,
    ErrorScaling,
    Recalibration,
    TransferMethod,
    TransferResult,
    TransferState,
    _SignedSplit,
    _assign_bounds,
    _offsets,
    _floor_series_scales,
    _residuals_by_series,
    _robust_scale_ratio,
    _raw_series_scales,
    _signed_residuals,
    _warn_biased,
)
from ._common.intervals import ResolvedIntervals, format_level, interval_quantiles


def _ensure_h_int64(res):
    """Cast the ``h`` column to Int64, preserving the input backend.

    Deep-copies the pandas result so callers can mutate it without writing
    through to the cached ``fcst_fitted_values_`` (narwhals' ``with_columns``
    shares column buffers on pandas without copy-on-write).
    """
    res = (
        nw.from_native(res, eager_only=True)
        .with_columns(nw.col("h").cast(nw.Int64))
        .to_native()
    )
    return ufp.copy_if_pandas(res, deep=True)


def _train_ends(ts: TimeSeries) -> DataFrame:
    df_constructor = pl_DataFrame if isinstance(ts.uids, pl_Series) else pd.DataFrame
    return df_constructor({ts.id_col: ts.uids, "train_end": ts.last_dates})


_REFIT_FIX_H = (
    "pass PredictionIntervals(h=h) to the `prediction_intervals` "
    "argument when refitting the model"
)


def _check_scores_horizon(cs_h: int, h: int, fix_h: str) -> None:
    if cs_h != 1 and cs_h < h:
        raise ValueError(
            "The `h` of the conformity scores should be equal to one or "
            f"greater or equal to `h`. To fix it, {fix_h}."
        )
    if cs_h == 1 and h > 1:
        _warn(
            "Prediction intervals are calculated using 1-step ahead cross-validation, "
            "with a constant width for all horizons. To vary the error by horizon, "
            f"{fix_h}."
        )


def _check_out_of_sample(
    cutoffs: DataFrame, train_ends: DataFrame, id_col: str
) -> None:
    # compared in python because the ids of `df` may have another dtype
    ends = dict(zip(train_ends[id_col].to_list(), train_ends["train_end"].to_list()))
    details = "; ".join(
        f"'{uid}' was trained up to {ends[uid]} but its first window starts after {cutoff}"
        for uid, cutoff in zip(cutoffs[id_col].to_list(), cutoffs["cutoff"].to_list())
        if uid in ends and cutoff < ends[uid]
    )
    if details:
        raise ValueError(
            "The backtest windows of series seen during training must start after "
            "the end of their training data, otherwise the intervals are computed "
            "on in-sample forecasts and are too narrow. Pass more observations after "
            "the training end or reduce the `n_windows` or `step_size` of the transfer "
            "method, or the `h` of `Recalibration`. Series are matched to the training series by id, "
            "so rename the ids of unrelated series that reuse them. "
            f"Series with in-sample windows: {details}."
        )


def _frozen_backtest(
    fcst: "MLForecast",
    new_df: DFType,
    n_windows: int,
    h: int,
    step_size: int,
    train_ends: Optional[DataFrame],
) -> DFType:
    """Run inference-only backtesting windows using already-fitted models.

    Unlike cross_validation, never calls fit — uses source-trained models throughout.
    step_size=1 is safe here (no refitting means no leakage from overlapping windows).
    Windows are computed per series (``ufp.backtest_splits``) so that series with
    unaligned ends each get cutoffs relative to their own last timestamp.
    If `train_ends` is given, the windows of the series in it must start after
    their training end.
    """
    ts = fcst.ts
    id_col, time_col, target_col = ts.id_col, ts.time_col, ts.target_col
    # future values of dynamic inputs come from each validation window
    future_cols = ts._future_input_cols
    missing = [c for c in future_cols if c not in nw.from_native(new_df).columns]
    if missing:
        raise ValueError(
            f"`df` must contain the future values of {missing} "
            "to compute transfer intervals."
        )
    max_lag = ts.keep_last_n or (max(ts.lags) if ts.lags else 0)
    required = h + (n_windows - 1) * step_size + max_lag + 1
    counts_df = ufp.counts_by_id(new_df, id_col)
    nw_counts = nw.from_native(counts_df)
    min_count = int(nw_counts["counts"].min())
    if min_count < required:
        bad = nw_counts.filter(nw_counts["counts"] < required)
        details = "; ".join(
            f"'{uid}' has {cnt} time steps"
            for uid, cnt in zip(bad[id_col].to_list(), bad["counts"].to_list())
        )
        raise ValueError(
            "Adapting the prediction intervals to new series with a frozen-model "
            "backtest (the `Recalibration` and `ErrorScaling` methods of `transfer`) "
            f"requires >= {required} time steps per series "
            f"(h={h}, n_windows={n_windows}, step_size={step_size}, max_lag={max_lag}). "
            f"Series too short: {details}. For point forecasts only, use "
            "`transfer(df)` without a method."
        )

    all_results = []
    splits = ufp.backtest_splits(
        new_df,
        n_windows=n_windows,
        h=h,
        id_col=id_col,
        time_col=time_col,
        freq=fcst.freq,
        step_size=step_size,
    )
    for i, (cutoffs, train, valid) in enumerate(splits):
        if i == 0 and train_ends is not None:
            _check_out_of_sample(cutoffs, train_ends, id_col)
        preds = fcst._transfer(train, None).predict(h=h, X_df=ts._future_inputs(valid))
        preds = ufp.join(preds, cutoffs, on=id_col, how="left")
        joined = ufp.join(
            valid[[id_col, time_col, target_col]],
            preds,
            on=[id_col, time_col],
        )
        expected_rows = h * len(nw.from_native(cutoffs))
        if len(nw.from_native(joined)) != expected_rows:
            raise ValueError(
                "Frozen-model backtest predictions did not align with the "
                "validation windows. This usually means some series "
                "have gaps in their time index; please fill the gaps and retry."
            )
        sort_idxs = ufp.maybe_compute_sort_indices(joined, id_col, time_col)
        if sort_idxs is not None:
            joined = ufp.take_rows(joined, sort_idxs)
        all_results.append(joined)

    return nw.to_native(nw.concat([nw.from_native(r) for r in all_results]))


class MLForecast:
    # Calibration state, set by ``fit``, ``load`` and ``transfer``. The defaults
    # are what an instance never fit with intervals holds.
    prediction_intervals: Optional[PredictionIntervals] = None
    _calibration_: Optional[Calibration] = None
    _train_ends_: Optional[DataFrame] = None
    _transfer_: Optional[TransferState] = None

    def __init__(
        self,
        models: Models,
        freq: Freq,
        lags: Optional[Lags] = None,
        lag_transforms: Optional[LagTransforms] = None,
        date_features: Optional[Iterable[DateFeature]] = None,
        num_threads: int = 1,
        target_transforms: Optional[List[TargetTransform]] = None,
        lag_transforms_namer: Optional[Callable] = None,
        date_features_as_dummies: bool = False,
        hooks: Optional[Sequence[Hook]] = None,
    ):
        """Forecasting pipeline

        Args:
            models (regressor or list of regressors): Models that will be trained and used to compute the forecasts.
            freq (str or int or pd.offsets.BaseOffset): Pandas offset, pandas offset alias, e.g. 'D', 'W-THU' or integer denoting the frequency of the series.
            lags (list of int, optional): Lags of the target to use as features. Defaults to None.
            lag_transforms (dict of int to list of functions, optional): Mapping of target lags to their transformations. Defaults to None.
            date_features (list of str, callable or CalendarFeature, optional): Features computed from the dates. Can be calendar features from `mlforecast.date_features` (listed by `mlforecast.date_features.available()`), date attributes of the dataframe backend or functions that will take the dates as input. Defaults to None.
            num_threads (int): Number of threads to use when computing the features. Use -1 to use all available CPU cores. Defaults to 1.
            target_transforms (list of transformers, optional): Transformations that will be applied to the target before computing the features and restored after the forecasting step. Defaults to None.
            lag_transforms_namer (callable, optional): Function that takes a transformation (either function or class), a lag and extra arguments and produces a name. Defaults to None.
            date_features_as_dummies (bool): If True, date features with a known finite range (e.g. `mlforecast.date_features.month`, 'dayofweek') are expanded into binary indicator columns named '{feature}_{value}' instead of being kept as ordinal integers. Defaults to False.
            hooks (sequence of Hook, optional): Objects notified when each stage (preprocess, fit, fit_model, predict, cross_validation, ...) starts, ends or fails, e.g. `mlforecast.hooks.Profiler`. They're dropped when the forecaster is pickled or deep-copied. Defaults to None.
        """
        if not isinstance(models, dict) and not isinstance(models, list):
            models = [models]
        if isinstance(models, list):
            model_names = _name_models([_get_model_name(m) for m in models])
            models_with_names = dict(zip(model_names, models))
        else:
            models_with_names = models
        self.models = models_with_names
        hooks_error = "hooks must be a sequence of Hook instances"
        if isinstance(hooks, Hook):
            raise TypeError(hooks_error)
        self.hooks = list(hooks or [])
        if any(not isinstance(hook, Hook) for hook in self.hooks):
            raise TypeError(hooks_error)
        num_threads = _resolve_num_threads(num_threads)
        self.ts = TimeSeries(
            freq=freq,
            lags=lags,
            lag_transforms=lag_transforms,
            date_features=date_features,
            num_threads=num_threads,
            target_transforms=target_transforms,
            lag_transforms_namer=lag_transforms_namer,
            date_features_as_dummies=date_features_as_dummies,
        )

    @property
    def horizon_features_(self) -> Dict[int, List[str]]:
        return self.ts.horizon_features_

    def __getstate__(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k != "hooks"}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.hooks = []

    def __copy__(self) -> "MLForecast":
        out = object.__new__(type(self))
        out.__dict__.update(self.__dict__)
        return out

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(models=[{', '.join(self.models.keys())}], "
            f"freq={self.freq}, "
            f"lag_features={list(self.ts.transforms.keys())}, "
            f"date_features={self.ts.date_features}, "
            f"num_threads={self.ts.num_threads})"
        )

    @property
    def freq(self):
        return self.ts.freq

    @classmethod
    def from_cv(cls, cv: "LightGBMCV") -> "MLForecast":
        """Create a forecaster from a fitted `LightGBMCV`.

        The forecaster uses the same features and `params` as the CV object, with the number of estimators set to its best iteration
        and the same `categorical_feature`, which `fit` uses unless `models_fit_kwargs` provides one for the model.
        Feature names in `categorical_feature` need the features as a DataFrame, so they can't be combined with `as_numpy=True`.

        Args:
            cv (LightGBMCV): Fitted CV object.

        Returns:
            MLForecast: Forecaster with a single `LGBMRegressor` model, named 'LGBMRegressor'.
        """
        if not hasattr(cv, "best_iteration_"):
            raise ValueError("LightGBMCV object must be fitted first.")
        from mlforecast.lgb_cv import _LGBMRegressor

        model = _LGBMRegressor(**{**cv.params, "n_estimators": cv.best_iteration_})
        model.categorical_feature = copy.copy(getattr(cv, "categorical_feature", None))
        return cls._from_ts(copy.deepcopy(cv.ts), models={"LGBMRegressor": model})

    @classmethod
    def _from_ts(
        cls,
        ts: TimeSeries,
        models: Models,
        *,
        models_: Optional[Dict[str, Any]] = None,
        prediction_intervals: Optional[PredictionIntervals] = None,
        calibration: Optional[Calibration] = None,
        train_ends: Optional[DataFrame] = None,
        transfer_: Optional[TransferState] = None,
    ) -> "MLForecast":
        """A forecaster around an already-built `TimeSeries`."""
        fcst = cls(models=models, freq=ts.freq)
        fcst.ts = ts
        if models_ is not None:
            fcst.models_ = models_
        fcst.prediction_intervals = prediction_intervals
        fcst._calibration_ = calibration
        fcst._train_ends_ = train_ends
        fcst._transfer_ = transfer_
        return fcst

    def _with_ts(self, ts: Optional[TimeSeries] = None) -> "MLForecast":
        """Shallow copy, optionally around `ts`.

        Whatever a nested fit, preprocess or predict leaves behind lands on the
        copy instead of on this instance.
        """
        out = copy.copy(self)
        if ts is not None:
            out.ts = ts
        return out

    def _validate_data(
        self,
        df: DataFrame,
        id_col: str,
        time_col: str,
    ) -> None:
        validate_df(df, id_col, time_col, self.freq)

    def _validate_data_or_warn(
        self,
        df: DataFrame,
        id_col: str,
        time_col: str,
        validate_data: bool,
    ) -> None:
        _validate_no_null_times(df, time_col)
        if validate_data:
            self._validate_data(df, id_col, time_col)
        else:
            if self.ts._get_pooled_features():
                _warn(
                    "Pooled (global_/bucket_by) lag transforms assume "
                    "a continuous, gap-free time grid. Data validation has been "
                    "disabled (validate_data=False), so timestamp gaps may "
                    "silently produce incorrect feature values. Consider "
                    "enabling validation or pre-validating your data."
                )

    def _get_dynamic_exog_cols(
        self,
        df_columns: List[str],
        id_col: str,
        time_col: str,
        target_col: str,
        static_features: Optional[List[str]],
        weight_col: Optional[str],
        non_feature_cols: Optional[List[str]],
    ) -> List[str]:
        return _get_dynamic_exog_cols(
            df_columns,
            _resolve_static_features(static_features, df_columns, id_col, weight_col),
            self.ts.features,
            self.ts._dummy_date_sources,
            (id_col, time_col, target_col, weight_col, *(non_feature_cols or [])),
        )

    def _resolve_horizon_features(
        self,
        df: DFType,
        id_col: str,
        time_col: str,
        target_col: str,
        static_features: Optional[List[str]],
        horizons: Optional[List[int]],
        horizon_features: Union[Dict[int, List[str]], List[str], None],
        weight_col: Optional[str],
        non_feature_cols: Optional[List[str]],
    ) -> Dict[int, List[str]]:
        """Map each horizon in `horizons` (normalized, 1-indexed) to its columns."""
        if horizon_features is None:
            return {}
        if horizons is None:
            raise ValueError(
                "`horizon_features` is only supported when using `horizons`."
            )
        max_horizon = horizons[-1]
        exog_cols = self._get_dynamic_exog_cols(
            list(df.columns),
            id_col=id_col,
            time_col=time_col,
            target_col=target_col,
            static_features=static_features,
            non_feature_cols=non_feature_cols,
            weight_col=weight_col,
        )
        exog_col_set = set(exog_cols)
        if isinstance(horizon_features, dict):
            resolved = {}
            for horizon, cols in horizon_features.items():
                if not _is_int(horizon) or horizon <= 0:
                    raise ValueError(
                        "`horizon_features` keys must be positive integers."
                    )
                horizon = int(horizon)
                if horizon not in horizons:
                    raise ValueError(
                        f"`horizon_features` includes horizon {horizon}, but the configured horizons are {horizons}."
                    )
                if not isinstance(cols, list) or any(
                    not isinstance(col, str) for col in cols
                ):
                    raise ValueError(
                        "Each value in `horizon_features` must be a list of column names."
                    )
                if not cols:
                    _warn(
                        f"`horizon_features` includes an empty list for horizon {horizon}. "
                        "This entry has no effect and can be removed."
                    )
                resolved[horizon] = list(dict.fromkeys(cols))
        elif isinstance(horizon_features, (list, tuple)):
            compiled_patterns = []
            for template in horizon_features:
                if not isinstance(template, str):
                    raise ValueError(
                        "All templates in `horizon_features` must be strings."
                    )
                if template.count("{h}") != 1:
                    raise ValueError(
                        "Each template in `horizon_features` must include exactly one '{h}' placeholder."
                    )
                pattern_str = (
                    "^"
                    + re.escape(template).replace(r"\{h\}", r"(?P<h>[1-9]\d*)")
                    + "$"
                )
                compiled_patterns.append(re.compile(pattern_str))
            resolved = {}
            matched_cols = set()
            for col in exog_cols:
                matched_horizon = None
                for compiled_pattern in compiled_patterns:
                    match = compiled_pattern.match(col)
                    if match is None:
                        continue
                    horizon = int(match.group("h"))
                    if horizon > max_horizon:
                        raise ValueError(
                            f"Column '{col}' maps to horizon {horizon}, but the maximum configured horizon is {max_horizon}."
                        )
                    if matched_horizon is not None and matched_horizon != horizon:
                        raise ValueError(
                            f"Column '{col}' matches multiple horizon templates with conflicting horizons."
                        )
                    matched_horizon = horizon
                if matched_horizon is not None:
                    resolved.setdefault(matched_horizon, []).append(col)
                    matched_cols.add(col)
            if horizon_features and not matched_cols:
                raise ValueError(
                    "No dynamic exogenous columns matched the `horizon_features` templates. "
                    "Please verify the template patterns."
                )
        else:
            raise ValueError(
                "`horizon_features` must be a dictionary that maps horizons to feature lists "
                "or a list of templates."
            )
        unknown_cols = sorted(
            {
                col
                for cols in resolved.values()
                for col in cols
                if col not in exog_col_set
            }
        )
        if unknown_cols:
            raise ValueError(
                "The following `horizon_features` columns were not found among the dynamic exogenous features: "
                f"{unknown_cols}."
            )
        return resolved

    @_stage("preprocess")
    def preprocess(
        self,
        df: DFType,
        *,
        id_col: str = "unique_id",
        time_col: str = "ds",
        target_col: str = "y",
        static_features: Optional[List[str]] = None,
        dropna: bool = True,
        keep_last_n: Optional[int] = None,
        horizons: Union[int, List[int], None] = None,
        horizon_features: Union[Dict[int, List[str]], List[str], None] = None,
        return_X_y: bool = False,
        as_numpy: bool = False,
        weight_col: Optional[str] = None,
        validate_data: bool = True,
        non_feature_cols: Optional[List[str]] = None,
    ) -> Union[DFType, Tuple[DFType, np.ndarray]]:
        """Add the features to `data`.

        Args:
            df (pandas DataFrame): Series data in long format.
            id_col (str): Column that identifies each serie. Defaults to 'unique_id'.
            time_col (str): Column that identifies each timestep, its values can be timestamps or integers. Defaults to 'ds'.
            target_col (str): Column that contains the target. Defaults to 'y'.
            static_features (list of str, optional): Names of the columns that are constant for each serie, whether or not they are features. Their values are repeated when forecasting. Other columns are dynamic and must be provided in `X_df` when predicting. Defaults to None (no static features).
            dropna (bool): Drop rows with missing values produced by the transformations. Defaults to True.
            keep_last_n (int, optional): Keep only these many records from each serie for the forecasting step. Can save time and memory if your features allow it. Pooled lag transforms (global_/bucket_by) with a window wider than this keep that wider window instead, since their shared aggregates have no per-series buffer to trim below it. Defaults to None.
            horizons (int or list of int, optional): Build one target per horizon for direct models instead of a single recursive target. An int builds horizons 1 to `horizons`, a list only those horizons (1-indexed), e.g. `[7, 14]`. Defaults to None.
            horizon_features (dict of int to list of str or list of str, optional): Horizon-specific dynamic exogenous features.
                A dict explicitly maps 1-indexed horizons to columns. A list holds templates with exactly one '{h}' placeholder (1-indexed), e.g. ['feature_h{h}'].
                Only supported when using `horizons`. Defaults to None.
            return_X_y (bool): Return a tuple with the features and the target. If False will return a single dataframe. Defaults to False.
            as_numpy (bool): Cast features to numpy array. Only works for `return_X_y=True`. Defaults to False.
            weight_col (str, optional): Column that contains the sample weights. Defaults to None.
            validate_data (bool): Run data quality validations before preprocessing. Warns about missing dates and raises on duplicate rows. Defaults to True.
            non_feature_cols (list of str, optional): Columns of the data that aren't passed to the models, e.g. `bucket_by` columns that should only define the buckets of pooled lag transforms. `bucket_by` columns that change over time are still required in `X_df` and in `update`. Not remembered between calls: pass it again to `cross_validation` or a later `fit`. Defaults to None (every column is a feature).

        Returns:
            DataFrame or tuple of pandas Dataframe and a numpy array: `df` plus added features and target(s).
        """
        # Run data validations if requested
        self._validate_data_or_warn(df, id_col, time_col, validate_data)
        horizons = _validate_horizons(horizons)
        resolved_horizon_features = self._resolve_horizon_features(
            df=df,
            id_col=id_col,
            time_col=time_col,
            target_col=target_col,
            static_features=static_features,
            non_feature_cols=non_feature_cols,
            horizons=horizons,
            horizon_features=horizon_features,
            weight_col=weight_col,
        )

        prep = self.ts.fit_transform(
            df,
            id_col=id_col,
            time_col=time_col,
            target_col=target_col,
            static_features=static_features,
            non_feature_cols=non_feature_cols,
            dropna=dropna,
            keep_last_n=keep_last_n,
            horizons=horizons,
            return_X_y=return_X_y,
            as_numpy=as_numpy,
            weight_col=weight_col,
            horizon_features=resolved_horizon_features,
        )
        self._drop_transfer_intervals()
        return prep

    def history_warmup(
        self,
        df: DFType,
        *,
        id_col: str = "unique_id",
        time_col: str = "ds",
        target_col: str = "y",
        static_features: Optional[List[str]] = None,
        keep_last_n: Optional[int] = None,
        weight_col: Optional[str] = None,
        horizons: Union[int, List[int], None] = None,
        horizon_features: Union[Dict[int, List[str]], List[str], None] = None,
        as_numpy: Optional[bool] = None,
        validate_data: bool = True,
        non_feature_cols: Optional[List[str]] = None,
    ) -> "MLForecast":
        """Build the internal state from `df` without computing the features.

        Runs the same state-building steps as `preprocess` (series storage,
        target transforms, lag-transform buffers, pooled aggregates, feature
        order) but skips materializing the features dataframe, which makes it
        much cheaper when the features themselves aren't needed. Use it to warm
        an instance whose models are already trained -- e.g. after unpickling,
        `MLForecast.load`, or assigning externally trained models to `models_`
        -- so that `update` and `predict` can be used without calling `fit` or
        `preprocess` first.

        History is trimmed like in `fit`: `keep_last_n` (explicit or inferred
        from the transforms) is applied after the transform states are warmed,
        so only the observations required for updates are kept.

        Args:
            df (pandas or polars DataFrame): Series data in long format.
            id_col (str): Column that identifies each serie. Defaults to 'unique_id'.
            time_col (str): Column that identifies each timestep, its values can be timestamps or integers. Defaults to 'ds'.
            target_col (str): Column that contains the target. Defaults to 'y'.
            static_features (list of str, optional): Names of the columns that are constant for each serie, whether or not they are features. Their values are repeated when forecasting. Other columns are dynamic and must be provided in `X_df` when predicting. Defaults to None (no static features).
            keep_last_n (int, optional): Keep only these many records from each serie for the forecasting step. Inferred from the transforms when None. Defaults to None.
            weight_col (str, optional): Column that contains the sample weights. Defaults to None.
            horizons (int or list of int, optional): Horizons the models were trained for when using one model per horizon: an int for horizons 1 to `horizons` or a list of 1-indexed horizons. Leave None for recursive models; when None, any value from a previous fit is preserved. Defaults to None.
            horizon_features (dict of int to list of str or list of str, optional): Horizon-specific dynamic exogenous columns the models were trained with, as a mapping of 1-indexed horizons to columns or a list of templates like ['feature_h{h}']. When None, any mapping from a previous fit is preserved. Defaults to None.
            as_numpy (bool, optional): Whether prediction passes a numpy array to the model instead of a dataframe. When None, any value from a previous fit is preserved (False for a fresh instance). Defaults to None.
            validate_data (bool): Run data quality validations before warming up. Warns about missing dates and raises on duplicate rows. Defaults to True.
            non_feature_cols (list of str, optional): Columns of the data that aren't passed to the models, e.g. `bucket_by` columns that should only define the buckets of pooled lag transforms. `bucket_by` columns that change over time are still required in `X_df` and in `update`. When None, keeps the ones from the last fit that are in `df`; pass `[]` to make every column a feature. Defaults to None.

        Returns:
            MLForecast: Forecast object with the internal state built from `df`.
        """
        self._validate_data_or_warn(df, id_col, time_col, validate_data)
        horizons = _validate_horizons(horizons)
        if non_feature_cols is None:
            non_feature_cols = self.ts._kept_non_feature_cols(df)
        resolved_horizon_features = None
        if horizon_features is not None:
            # without horizons, preserve the model shape from a previous fit (e.g.
            # an unpickled instance being re-warmed), same as TimeSeries.history_warmup
            resolved_horizon_features = self._resolve_horizon_features(
                df=df,
                id_col=id_col,
                time_col=time_col,
                target_col=target_col,
                static_features=static_features,
                non_feature_cols=non_feature_cols,
                horizons=horizons if horizons is not None else self.ts._horizons,
                horizon_features=horizon_features,
                weight_col=weight_col,
            )
        elif self.ts.horizon_features_:
            # Preserving the mapping from a previous fit (the explicit branch
            # above re-validates it). `_fit` rebuilds `features_order_` from
            # `df.columns`, so a preserved mapping referencing exog columns
            # absent from `df` would otherwise surface as a raw ``KeyError``
            # deep inside ``predict``. Validate it eagerly here instead.
            exog_cols = set(
                self._get_dynamic_exog_cols(
                    list(df.columns),
                    id_col=id_col,
                    time_col=time_col,
                    target_col=target_col,
                    static_features=static_features,
                    non_feature_cols=non_feature_cols,
                    weight_col=weight_col,
                )
            )
            missing = {
                col for cols in self.ts.horizon_features_.values() for col in cols
            } - exog_cols
            if missing:
                raise ValueError(
                    "Preserved `horizon_features` reference columns missing from "
                    f"the warmup data's dynamic exogenous features: {sorted(missing)}. "
                    "Pass `horizon_features` explicitly to reconfigure the model "
                    "shape, or include the columns in `df`."
                )
        self.ts.history_warmup(
            df,
            id_col=id_col,
            time_col=time_col,
            target_col=target_col,
            static_features=static_features,
            non_feature_cols=non_feature_cols,
            keep_last_n=keep_last_n,
            weight_col=weight_col,
            horizons=horizons,
            as_numpy=as_numpy,
            horizon_features=resolved_horizon_features,
        )
        self._drop_transfer_intervals()
        return self

    def _drop_transfer_intervals(self) -> None:
        # they were computed for the previous series
        if self._transfer_ is not None:
            self._transfer_ = TransferState()

    def _fit_model(
        self,
        name: str,
        model: BaseEstimator,
        X: Union[DataFrame, np.ndarray],
        y: np.ndarray,
        model_fit_kwargs: Optional[dict[str, Any]],
        h: Optional[int] = None,
    ) -> BaseEstimator:
        fit_kwargs = dict(model_fit_kwargs or {})
        weight_col = self.ts.weight_col
        if weight_col is not None:
            fit_kwargs["sample_weight"] = (
                X[:, 0] if isinstance(X, np.ndarray) else X[weight_col]
            )
            X = self._drop_weight(X)
        if isinstance(model, CatBoostRegressor):
            # CatBoost consumes pandas, not polars; convert at the model input boundary
            if isinstance(X, pl_DataFrame):
                X = X.to_pandas()
            sample_weight = fit_kwargs.get("sample_weight")
            if isinstance(sample_weight, pl_Series):
                fit_kwargs["sample_weight"] = sample_weight.to_numpy()
        with _span(
            self,
            "fit_model",
            name=name,
            model=model,
            X=X,
            y=y,
            fit_kwargs=fit_kwargs,
            h=h,
        ) as span:
            span.result = clone(model).fit(X, y, **fit_kwargs)
        return span.result

    def _drop_weight(
        self, X: Union[DataFrame, np.ndarray]
    ) -> Union[DataFrame, np.ndarray]:
        """`X` without the weight column, which is always the first one."""
        if self.ts.weight_col is None:
            return X
        if isinstance(X, np.ndarray):
            return X[:, 1:]
        return ufp.drop_columns(X, self.ts.weight_col)

    def _check_models_fit_kwargs(
        self, models_fit_kwargs: Optional[dict[str, dict[str, Any]]]
    ) -> dict[str, dict[str, Any]]:
        models_fit_kwargs = models_fit_kwargs or {}
        unknown_models = set(models_fit_kwargs) - set(self.models)
        if unknown_models:
            raise ValueError(
                f"The following model names in `model_fit_kwargs` are not recognized: {unknown_models}. "
                f"Valid model names are: {list(self.models)}."
            )
        return models_fit_kwargs

    @_stage("fit_models")
    def fit_models(
        self,
        X: Union[DataFrame, np.ndarray],
        y: np.ndarray,
        models_fit_kwargs: Optional[dict[str, dict[str, Any]]] = None,
    ) -> "MLForecast":
        """Manually train models. Use this if you called `MLForecast.preprocess` beforehand.

        Args:
            X (pandas or polars DataFrame or numpy array): Features.
            y (numpy array): Target.
            models_fit_kwargs (dict, optional): Keyword arguments for each model's fit method.

        Returns:
            MLForecast: Forecast object with trained models.
        """
        models_fit_kwargs = self._check_models_fit_kwargs(models_fit_kwargs)
        # reset first, so a failed refit doesn't leave the previous models
        self.models_: Dict[str, Union[BaseEstimator, Dict[int, BaseEstimator]]] = {}
        for name, model in self.models.items():
            self.models_[name] = self._fit_model(
                name, model, X, y, models_fit_kwargs.get(name)
            )
        self._train_ends_ = _train_ends(self.ts)
        self._transfer_ = None
        return self

    def _fit_direct_models(
        self,
        prep: DFType,
        original_df: DFType,
        models_fit_kwargs: Optional[dict[str, dict[str, Any]]] = None,
        fitted: bool = False,
    ) -> "MLForecast":
        """Train one model per horizon, keyed by the 1-indexed horizon.

        With `fitted=True` also stores the in-sample predictions.
        """
        ts = self.ts
        assert ts._horizons is not None
        models_fit_kwargs = self._check_models_fit_kwargs(models_fit_kwargs)
        self.models_ = {name: {} for name in self.models}
        weight = [] if ts.weight_col is None else [ts.weight_col]
        parts = []
        # each horizon's features are built once and shared by all the models
        for h in ts._horizons:
            X_h, y_h, valid = ts._horizon_X(
                prep, original_df, h, weight + ts._horizon_feature_cols(h)
            )
            for name, model in self.models.items():
                self.models_[name][h] = self._fit_model(  # type: ignore[index]
                    name, model, X_h, y_h, models_fit_kwargs.get(name), h
                )
            if fitted:
                X_h = self._drop_weight(X_h)
                parts.append(self._direct_fitted_part(prep, valid, X_h, y_h, h))
        if fitted:
            self.fcst_fitted_values_ = self._concat_direct_fitted(parts)
        self._train_ends_ = _train_ends(ts)
        self._transfer_ = None
        return self

    def _calibrate(
        self,
        df: DFType,
        intervals: ResolvedIntervals,
        id_col: str,
        time_col: str,
        target_col: str,
        **cv_kwargs: Any,
    ) -> Calibration:
        """Signed residuals of a cross validation that fits the models once."""
        min_size = ufp.counts_by_id(df, id_col)["counts"].min()
        h, n_windows = intervals.h, intervals.n_windows
        min_samples = h + (n_windows - 1) * intervals.step_size + 1
        if min_size < min_samples:
            raise ValueError(
                "Minimum required samples in each serie for the prediction intervals "
                f"settings are: {min_samples}, shortest serie has: {min_size}. "
                "Please reduce the number of windows, horizon or remove those series."
            )
        # cross-validation fits the TimeSeries it runs on and leaves CV state
        # behind; run it on a copy so `self` only carries what `fit` sets afterwards
        scratch = self._with_ts(self.ts._clone_cold())
        cv_results = scratch.cross_validation(
            df=df,
            n_windows=n_windows,
            h=h,
            step_size=intervals.step_size,
            refit=False,
            id_col=id_col,
            time_col=time_col,
            target_col=target_col,
            prediction_intervals=None,
            **cv_kwargs,
        )
        uids, residuals = _residuals_by_series(
            cv_results, list(self.models.keys()), id_col, target_col, n_windows, h
        )
        source_scales = _raw_series_scales(
            df=df,
            id_col=id_col,
            time_col=time_col,
            target_col=target_col,
            methods=("mad", "std"),
        )
        return Calibration(
            residuals=residuals,
            uids=uids,
            method=intervals.method,
            source_scales=source_scales,
        )

    def _invert_transforms_fitted(self, df: DFType) -> DFType:
        if self.ts.target_transforms is None:
            return df
        if any(
            isinstance(tfm, _BaseGroupedArrayTargetTransform)
            for tfm in self.ts.target_transforms
        ):
            model_cols = [
                c for c in df.columns if c not in (self.ts.id_col, self.ts.time_col)
            ]
            id_counts = ufp.counts_by_id(df, self.ts.id_col)
            sizes = id_counts["counts"].to_numpy().astype(np.int64)
            indptr = np.append(0, sizes.cumsum())
        for tfm in self.ts.target_transforms[::-1]:
            if isinstance(tfm, _BaseGroupedArrayTargetTransform):
                if self.ts._dropped_series is not None:
                    idxs = np.delete(
                        np.arange(self.ts.ga.n_groups), self.ts._dropped_series
                    )
                    tfm = tfm.take(idxs)
                for col in model_cols:
                    ga = GroupedArray(df[col].to_numpy(), indptr)
                    ga = tfm.inverse_transform_fitted(ga)
                    df = ufp.assign_columns(df, col, ga.data)
            else:
                df = tfm.inverse_transform(df)
        return df

    def _extract_X_y(
        self,
        prep: DFType,
        target_col: str,
        weight_col: Optional[str],
    ) -> Tuple[Union[DFType, np.ndarray], np.ndarray]:
        x_cols = self.ts.features_order_
        if weight_col is not None:
            x_cols = [weight_col, *x_cols]
        return prep[x_cols], prep[target_col].to_numpy()

    def _compute_fitted_values(
        self,
        base: DFType,
        X: Union[DFType, np.ndarray],
        y: np.ndarray,
        id_col: str,
        time_col: str,
        target_col: str,
    ) -> DFType:
        X = self._drop_weight(X)
        base = ufp.copy_if_pandas(base, deep=False)
        sort_idxs = ufp.maybe_compute_sort_indices(base, id_col, time_col)
        if sort_idxs is not None:
            base = ufp.take_rows(base, sort_idxs)
            X = ufp.take_rows(X, sort_idxs)
            y = y[sort_idxs]
        fitted_values = ufp.assign_columns(base, target_col, y)
        for name, model in self.models_.items():
            assert not isinstance(model, dict)  # mypy
            preds = model.predict(X)
            fitted_values = ufp.assign_columns(fitted_values, name, preds)
        fitted_values = self._invert_transforms_fitted(fitted_values)
        self._stop_storing_fitted()
        return fitted_values

    def _direct_fitted_part(
        self,
        prep: DFType,
        valid: np.ndarray,
        X: Union[DFType, np.ndarray],
        y: np.ndarray,
        h: int,
    ) -> DFType:
        """In-sample predictions of the horizon `h` models for the `valid` rows of `prep`."""
        ts = self.ts
        ids_times = [ts.id_col, ts.time_col]
        part = ufp.filter_with_mask(prep[ids_times], valid)
        part = ufp.assign_columns(part, ts.target_col, y)
        for name, horizon_models in self.models_.items():
            assert isinstance(horizon_models, dict)  # mypy
            part = ufp.assign_columns(part, name, horizon_models[h].predict(X))
        # the inverse target transforms expect the rows sorted by series and time
        sort_idxs = ufp.maybe_compute_sort_indices(part, *ids_times)
        if sort_idxs is not None:
            part = ufp.take_rows(part, sort_idxs)
        part = self._invert_transforms_fitted(part)
        return ufp.assign_columns(part, "h", np.int64(h))

    def _concat_direct_fitted(self, parts: List[DFType]) -> DFType:
        self._stop_storing_fitted()
        return ufp.drop_index_if_pandas(
            ufp.vertical_concat(parts, match_categories=False)
        )

    def _compute_direct_fitted_values(
        self, prep: DFType, original_df: DFType
    ) -> DFType:
        """In-sample predictions of each horizon's models, with an `h` column."""
        ts = self.ts
        assert ts._horizons is not None
        parts = []
        for h in ts._horizons:
            X_h, y_h, valid = ts._horizon_X(
                prep, original_df, h, ts._horizon_feature_cols(h)
            )
            parts.append(self._direct_fitted_part(prep, valid, X_h, y_h, h))
        return self._concat_direct_fitted(parts)

    def _stop_storing_fitted(self) -> None:
        if self.ts.target_transforms is not None:
            for tfm in self.ts.target_transforms[::-1]:
                if hasattr(tfm, "store_fitted"):
                    tfm.store_fitted = False
                if hasattr(tfm, "fitted_"):
                    tfm.fitted_ = []

    def _compute_recursive_fitted_values_on_demand(
        self,
        h: int,
        train_df: Optional[DFType] = None,
    ) -> pd.DataFrame:
        # `h` and transform constraints are validated in `forecast_fitted_values`.
        # This intentionally mirrors the existing recursive prediction engine:
        # feature updates are vectorized across series at each step, but origins
        # are advanced one at a time to preserve parity with `predict`. A fully
        # origin-batched rollout would require a separate recursive engine.
        if train_df is None:
            if not hasattr(self, "_fitted_train_df_"):
                raise ValueError(
                    "Training data for multi-step fitted values was not cached. "
                    "Pass `train_df` to `forecast_fitted_values` or refit with "
                    "`cache_train_df=True`."
                )
            train_df = self._fitted_train_df_

        id_col = self.ts.id_col
        time_col = self.ts.time_col
        target_col = self.ts.target_col
        dynamic = self.ts._future_input_cols
        key_statics = [
            c for c in self.ts._key_cols if c in self.ts.static_features_.columns
        ]
        used_cols = [id_col, time_col, target_col, *key_statics, *dynamic]
        # pandas-only algorithm; converts to pandas at its boundary
        if isinstance(train_df, pd.DataFrame):
            train_pd = train_df[used_cols]
        else:
            train_pd = train_df.select(used_cols).to_pandas()

        one_step = self.fcst_fitted_values_
        # pandas-only algorithm; converts to pandas at its boundary
        if isinstance(one_step, pd.DataFrame):
            one_step_pd = one_step[[self.ts.id_col, self.ts.time_col]]
        else:
            one_step_pd = one_step.select(
                [self.ts.id_col, self.ts.time_col]
            ).to_pandas()

        got, expected = train_pd[time_col].dtype, one_step_pd[time_col].dtype
        msg = (
            "No rows of `train_df` match the (id, time) pairs with one-step "
            "fitted values from `fit`."
        )
        got_dtypes = [train_df[c].dtype for c in (id_col, time_col)]
        fit_dtypes = [self.fcst_fitted_values_[c].dtype for c in (id_col, time_col)]
        if got_dtypes != fit_dtypes:
            msg += (
                f" Check that its `{id_col}` and `{time_col}` columns have the "
                f"dtypes used in `fit` (got {got_dtypes[0]} and {got_dtypes[1]}, "
                f"expected {fit_dtypes[0]} and {fit_dtypes[1]})."
            )
        # float -> int truncates
        if pd.api.types.is_float_dtype(got) and not pd.api.types.is_float_dtype(
            expected
        ):
            raise ValueError(msg)
        if got != expected:
            try:
                train_pd[time_col] = train_pd[time_col].astype(expected)
            except (TypeError, ValueError) as e:
                raise ValueError(msg) from e
        uids = self.ts.uids
        if not isinstance(uids, pd.Index):
            uids = pd.Index(uids.to_pandas())
        uid_pos = uids.get_indexer(train_pd[id_col])
        known = uid_pos >= 0
        # series are matched to the fitted ones by value; unknown ids are skipped
        if len(train_pd) and not known.any():
            raise ValueError(msg)
        if not known.all():
            train_pd = train_pd[known]
            uid_pos = uid_pos[known]
        # follow fit's series order, whatever order train_df's encoding has
        order = train_pd[time_col].argsort(kind="stable").to_numpy()
        order = order[np.argsort(uid_pos[order], kind="stable")]
        uid_pos = uid_pos[order]
        train_pd = train_pd.take(order).reset_index(drop=True)
        # take fit's id dtype and categories
        train_pd[id_col] = uids.take(uid_pos)
        has_value_all = pd.MultiIndex.from_frame(train_pd[[id_col, time_col]]).isin(
            pd.MultiIndex.from_frame(one_step_pd)
        )
        # series with one-step values whose times all miss them
        if not has_value_all.any() and one_step_pd[id_col].isin(train_pd[id_col]).any():
            raise ValueError(msg)
        _warn("Computing recursive fitted values for h>1 on demand can be slow.")
        x_cols = [id_col, time_col, *dynamic]
        obs_cols = [id_col, time_col, target_col, *dynamic]
        model_names = list(self.models_.keys())
        # pandas-only algorithm; converts to pandas at its boundary
        if isinstance(self.ts.static_features_, pd.DataFrame):
            static_features_pd = self.ts.static_features_
        else:
            static_features_pd = self.ts.static_features_.to_pandas()
        # `update` keeps what the target transforms learned from the history
        # they were fit on (e.g. the mean and scale of a scaler), so advancing
        # with it would forecast every origin with the statistics of the first
        # one. `Differences` learns nothing, the rest are fit again per origin.
        advance_with_updates = all(
            isinstance(tfm, Differences) for tfm in self.ts.target_transforms or []
        )

        def warm_ts(hist: pd.DataFrame, statics: pd.DataFrame) -> TimeSeries:
            # a one-series instance wearing the parent's statics and feature
            # order; `hist` only carries the static key columns
            ts = self.ts._clone_warm(
                hist, static_features=[id_col, *key_statics], non_feature_cols=None
            )
            ts.static_features_ = statics.reset_index(drop=True)
            ts.static_features = self.ts.static_features
            ts.features_order_ = list(self.ts.features_order_)
            return ts

        bounds = np.flatnonzero(np.diff(uid_pos, prepend=-1, append=-1))
        parts = []
        for start, end in zip(bounds[:-1], bounds[1:]):
            group = train_pd.iloc[start:end]
            # every step needs a one-step value: a dynamic key can send a step
            # to a bucket whose feature is still NaN
            has_value = has_value_all[start:end]
            n_origins = max(len(group) - h, 0)
            # missing[i] counts the steps before i without a one-step value
            missing = np.concatenate([[0], np.cumsum(~has_value)])
            ok = missing[h + 1 : h + 1 + n_origins] == missing[1 : 1 + n_origins]
            valid_origins = np.flatnonzero(ok)
            if not valid_origins.size:
                continue

            # Fit once on the first valid origin and then move through origins.
            first_origin = valid_origins[0]
            statics = static_features_pd.iloc[[uid_pos[start]]]
            temp_ts = warm_ts(group.iloc[: first_origin + 1], statics)

            obs_frame = group[obs_cols]
            current_origin = first_origin
            preds_last: Dict[str, list] = {m: [] for m in model_names}
            for origin_idx in valid_origins:
                if origin_idx > current_origin:
                    if advance_with_updates:
                        # Advance the state to the current origin with observed values.
                        temp_ts.update(
                            obs_frame.iloc[current_origin + 1 : origin_idx + 1]
                        )
                    else:
                        temp_ts = warm_ts(group.iloc[: origin_idx + 1], statics)
                    current_origin = origin_idx

                future = group.iloc[origin_idx + 1 : origin_idx + h + 1]
                X_df = future[x_cols] if dynamic else None
                preds = temp_ts.predict(models=self.models_, horizon=h, X_df=X_df)
                for model_name in model_names:
                    preds_last[model_name].append(preds[model_name].iloc[-1])

            targets = valid_origins + h
            part = {
                c: group[c].iloc[targets].reset_index(drop=True)
                for c in (id_col, time_col, target_col)
            }
            parts.append(pd.DataFrame({**part, **preds_last, "h": h}))

        if not parts:
            cols = [id_col, time_col, target_col, *model_names, "h"]
            return pd.DataFrame(columns=cols)
        return pd.concat(parts, ignore_index=True)

    @_stage("fit")
    def fit(
        self,
        df: DataFrame,
        *,
        id_col: str = "unique_id",
        time_col: str = "ds",
        target_col: str = "y",
        static_features: Optional[List[str]] = None,
        dropna: bool = True,
        keep_last_n: Optional[int] = None,
        horizons: Union[int, List[int], None] = None,
        horizon_features: Union[Dict[int, List[str]], List[str], None] = None,
        prediction_intervals: Optional[PredictionIntervals] = None,
        fitted: bool = False,
        as_numpy: bool = False,
        weight_col: Optional[str] = None,
        models_fit_kwargs: Optional[dict[str, dict[str, Any]]] = None,
        validate_data: bool = True,
        cache_train_df: bool = True,
        non_feature_cols: Optional[List[str]] = None,
    ) -> "MLForecast":
        """Apply the feature engineering and train the models.

        Args:
            df (pandas or polars DataFrame): Series data in long format.
            id_col (str): Column that identifies each serie. Defaults to 'unique_id'.
            time_col (str): Column that identifies each timestep, its values can be timestamps or integers. Defaults to 'ds'.
            target_col (str): Column that contains the target. Defaults to 'y'.
            static_features (list of str, optional): Names of the columns that are constant for each serie, whether or not they are features. Their values are repeated when forecasting. Other columns are dynamic and must be provided in `X_df` when predicting. Defaults to None (no static features).
            dropna (bool): Drop rows with missing values produced by the transformations. Defaults to True.
            keep_last_n (int, optional): Keep only these many records from each serie for the forecasting step. Can save time and memory if your features allow it. Pooled lag transforms (global_/bucket_by) with a window wider than this keep that wider window instead, since their shared aggregates have no per-series buffer to trim below it. Defaults to None.
            horizons (int or list of int, optional): Train one model per horizon instead of a recursive model. An int trains models for horizons 1 to `horizons`, a list trains models only for those horizons (1-indexed), e.g. `[7, 14]`. The models are stored in `models_` keyed by horizon. Defaults to None.
            horizon_features (dict of int to list of str or list of str, optional): Horizon-specific dynamic exogenous features.
                A dict explicitly maps 1-indexed horizons to columns. A list holds templates with exactly one '{h}' placeholder (1-indexed), e.g. ['feature_h{h}'].
                Only supported when using `horizons`. Defaults to None.
            prediction_intervals (PredictionIntervals, optional): Configuration to calibrate prediction intervals (Conformal Prediction). Defaults to None.
            fitted (bool): Save in-sample predictions. Defaults to False.
            as_numpy (bool): Cast features to numpy array. Defaults to False.
            weight_col (str, optional): Column that contains the sample weights. Defaults to None.
            models_fit_kwargs (dict, optional): Keyword arguments for each model's fit method. Defaults to None.
            validate_data (bool): Run data quality validations before fitting. Warns about missing dates and raises on duplicate rows. Defaults to True.
            cache_train_df (bool): Cache a copy of the training data when `fitted=True` so
                `forecast_fitted_values(h>1)` can be called later for recursive models without
                passing `train_df`. Disable this to avoid the memory overhead and pass
                `train_df` directly to `forecast_fitted_values` when needed. Defaults to True.
            non_feature_cols (list of str, optional): Columns of the data that aren't passed to the models, e.g. `bucket_by` columns that should only define the buckets of pooled lag transforms. `bucket_by` columns that change over time are still required in `X_df` and in `update`. Not remembered between calls: pass it again to `cross_validation` or a later `fit`. Defaults to None (every column is a feature).

        Returns:
            MLForecast: Forecast object with series values and trained models.
        """
        if fitted and self.ts.target_transforms is not None:
            for tfm in self.ts.target_transforms:
                if hasattr(tfm, "store_fitted"):
                    tfm.store_fitted = True
        self.prediction_intervals = prediction_intervals
        self._calibration_ = None
        horizons = _validate_horizons(horizons)
        if prediction_intervals is not None:
            intervals = prediction_intervals.resolve(
                None if horizons is None else horizons[-1]
            )
            if horizons is not None and not set(range(1, intervals.h + 1)) <= set(
                horizons
            ):
                # largest h with a model for every step from 1 to h
                max_h = next(
                    (i for i, x in enumerate(horizons) if x != i + 1), len(horizons)
                )
                fixes = [] if max_h == len(horizons) else ["pass an int as `horizons`"]
                if max_h:
                    fixes.append(f"pass `PredictionIntervals(h=...)` with h <= {max_h}")
                fix = " or ".join(fixes) + "."
                fix = fix[0].upper() + fix[1:]
                raise ValueError(
                    "Prediction intervals require a model for every step of their "
                    f"`h`. {fix}"
                )
            self._calibration_ = self._calibrate(
                df=df,
                intervals=intervals,
                id_col=id_col,
                time_col=time_col,
                target_col=target_col,
                static_features=static_features,
                non_feature_cols=non_feature_cols,
                dropna=dropna,
                keep_last_n=keep_last_n,
                horizons=horizons,
                horizon_features=horizon_features,
                as_numpy=as_numpy,
            )
        prep = self.preprocess(
            df=df,
            id_col=id_col,
            time_col=time_col,
            target_col=target_col,
            static_features=static_features,
            non_feature_cols=non_feature_cols,
            dropna=dropna,
            keep_last_n=keep_last_n,
            horizons=horizons,
            horizon_features=horizon_features,
            # direct models select their features per horizon from the frame
            return_X_y=horizons is None and not fitted,
            as_numpy=as_numpy,
            weight_col=weight_col,
            validate_data=validate_data,
        )
        if horizons is not None:
            # same arguments as `fit_models`; each `fit_model` carries its own X and y
            with _span(
                self, "fit_models", X=None, y=None, models_fit_kwargs=models_fit_kwargs
            ) as span:
                span.result = self._fit_direct_models(
                    prep, df, models_fit_kwargs, fitted
                )
        else:
            if isinstance(prep, tuple):
                X, y = prep
            else:
                base = prep[[id_col, time_col]]
                X, y = self._extract_X_y(prep, target_col, weight_col)
                if as_numpy:
                    X = ufp.to_numpy(X)
            del prep
            self.fit_models(X, y, models_fit_kwargs)
            if fitted:
                self.fcst_fitted_values_ = ufp.drop_index_if_pandas(
                    self._compute_fitted_values(
                        base=base,
                        X=X,
                        y=y,
                        id_col=id_col,
                        time_col=time_col,
                        target_col=target_col,
                    )
                )
        if fitted:
            # multi-step recursive fitted values are computed from the training data
            if horizons is None and cache_train_df:
                self._fitted_train_df_ = ufp.copy_if_pandas(df, deep=True)
            elif hasattr(self, "_fitted_train_df_"):
                delattr(self, "_fitted_train_df_")
        return self

    def forecast_fitted_values(
        self,
        level: Optional[List[Union[int, float]]] = None,
        *,
        h: int = 1,
        train_df: Optional[DFType] = None,
    ) -> DataFrame:
        """Access in-sample predictions.

        Args:
            level (list of ints or floats, optional): Confidence levels between 0 and 100 for prediction intervals. Defaults to None.
            h (int): Forecast horizon for fitted values. Defaults to 1.
                For recursive models and ``h>1``, values are computed on demand and are not available
                when global or grouped lag transforms are configured. A recursive ``h>1`` value is
                returned only when each of its ``h`` steps has an ``h=1`` fitted value, so with
                ``dropna=True`` steps whose features are null in ``fit`` are skipped.
            train_df (pandas or polars DataFrame, optional): Training data to use when computing
                recursive fitted values for ``h>1`` on demand. Pass this to avoid caching a full
                copy of the training data on the fitted object. Defaults to None.

        Returns:
            pandas or polars DataFrame: DataFrame with the following columns:

            - ``id_col``: series identifier.
            - ``time_col``: timestamp of the predicted observation.
            - ``target_col``: actual observed value.
            - ``h``: number of steps ahead the prediction was made. For recursive models
              this equals the ``h`` argument. For direct models (``horizons``) it
              reflects the specific horizon step (1-indexed) at which each row was
              predicted, one of the trained horizons.
            - One column per model with the fitted (in-sample) predictions.
            - If ``level`` is provided, additional columns with the lower and upper
              bounds of the prediction intervals for each model and confidence level.
        """
        if not hasattr(self, "fcst_fitted_values_"):
            raise Exception("Please run the `fit` method using `fitted=True`")
        if not isinstance(h, int) or h < 1:
            raise ValueError("`h` must be a positive integer.")
        if not self.models_:
            if h != 1:
                raise ValueError(
                    "No fitted models available to compute multi-step fitted values."
                )
            res = self.fcst_fitted_values_
            if "h" not in res.columns:
                res = ufp.assign_columns(res, "h", np.int64(h))
            return _ensure_h_int64(res)

        if isinstance(next(iter(self.models_.values())), dict):
            res = self.fcst_fitted_values_
            if "h" not in res.columns:
                raise ValueError(
                    "Direct fitted values are missing horizon information. "
                    "Please refit the model with the current version."
                )
            res = ufp.drop_index_if_pandas(
                nw.to_native(
                    nw.from_native(res, eager_only=True).filter(nw.col("h") == h)
                )
            )
            available = sorted(
                nw.from_native(self.fcst_fitted_values_, eager_only=True)["h"]
                .unique()
                .to_list()
            )
            if len(res) == 0:
                raise ValueError(
                    f"No fitted values found for h={h}. Available horizons: {available}."
                )
        else:
            if h == 1:
                res = self.fcst_fitted_values_
            else:
                if self.ts._pools_across_series:
                    raise ValueError(
                        "On-demand recursive fitted values for `h>1` are not supported when using "
                        f"pooled lag transforms whose bucket_by doesn't include '{self.ts.id_col}'."
                    )
                res_pd = self._compute_recursive_fitted_values_on_demand(
                    h, train_df=train_df
                )
                # convert the pandas-only recursive result back to the origin backend
                if isinstance(self.fcst_fitted_values_, pd.DataFrame):
                    res = res_pd
                else:
                    res = pl.from_pandas(res_pd)
                # match h=1's dtypes, which the pandas round trip loses
                id_col, time_col = self.ts.id_col, self.ts.time_col
                for col in (id_col, time_col, self.ts.target_col, *self.models_):
                    dtype = self.fcst_fitted_values_[col].dtype
                    res = ufp.assign_columns(res, col, ufp.cast(res[col], dtype))
        if "h" not in res.columns:
            res = ufp.assign_columns(res, "h", np.int64(h))
        res = _ensure_h_int64(res)
        if level is not None:
            res = ufp.add_insample_levels(
                res,
                models=list(self.models_.keys()),
                level=[format_level(lv) for lv in level],
                id_col=self.ts.id_col,
                target_col=self.ts.target_col,
            )
        return res

    def make_future_dataframe(self, h: int) -> DataFrame:
        """Create a dataframe with all ids and future times in the forecasting horizon.

        Args:
            h (int): Number of periods to predict.

        Returns:
            pandas or polars DataFrame: DataFrame with expected ids and future times
        """
        if not hasattr(self.ts, "id_col"):
            raise ValueError("You must call fit first")
        return ufp.make_future_dataframe(
            uids=self.ts.uids,
            last_times=self.ts.last_dates,
            freq=self.freq,
            h=h,
            id_col=self.ts.id_col,
            time_col=self.ts.time_col,
        )

    def get_missing_future(self, h: int, X_df: DFType) -> DFType:
        """Get the missing id and time combinations in `X_df`.

        Args:
            h (int): Number of periods to predict.
            X_df (pandas or polars DataFrame): Dataframe with the future exogenous features. Should have the id column and the time column.

        Returns:
            pandas or polars DataFrame: DataFrame with expected ids and future times missing in `X_df`
        """
        expected = self.make_future_dataframe(h=h)
        ids = [self.ts.id_col, self.ts.time_col]
        return ufp.anti_join(expected, X_df[ids], on=ids)

    def _check_fitted(self) -> None:
        if not hasattr(self, "models_"):
            raise ValueError(
                "No fitted models found. You have to call fit or preprocess + fit_models. "
                "If you used cross_validation before please fit again."
            )
        # one model per horizon is stored as a dict keyed by horizon
        first_model_is_multi = isinstance(next(iter(self.models_.values())), dict)
        is_direct = self.ts._horizons is not None
        if first_model_is_multi and not is_direct:
            raise ValueError(
                "Found one model per horizon but no `horizons`. "
                "If you ran preprocess after fit please run fit again."
            )
        elif not first_model_is_multi and is_direct:
            raise ValueError(
                "Found a single model for all horizons but the series were "
                "preprocessed with `horizons`. "
                "If you ran preprocess after fit please run fit again."
            )

    def transfer(
        self,
        df: DFType,
        method: Optional[TransferMethod] = None,
    ) -> "MLForecast":
        """Forecaster that uses the trained models to continue the series in `df`.

        Args:
            df (pandas or polars DataFrame): Series data to continue from. Should have the same structure as the one used to fit the model, including any features and the `bucket_by` columns. Other columns listed in `non_feature_cols` at fit can be left out.
            method (Recalibration, ErrorScaling or ScaleAlignment, optional): How to compute the prediction intervals of the series in `df`, from `df` when `transfer` is called. The backtest windows of series seen during training (matched by id) must start after the end of their training data. Defaults to None (no prediction intervals).

        Returns:
            MLForecast: Forecast object for the series in `df` that shares the trained models. This instance is not modified.
        """
        if method is not None and not isinstance(method, get_args(TransferMethod)):
            hint = (
                f" Pass an instance, e.g. `{method.__name__}()`."
                if isinstance(method, type)
                else ""
            )
            raise TypeError(
                "`method` must be a `Recalibration`, `ErrorScaling` or `ScaleAlignment` "
                f"from `mlforecast.conformal_prediction`, got {method!r}.{hint}"
            )
        return self._transfer(df, method)

    def _transfer(
        self,
        df: DFType,
        method: Optional[TransferMethod],
    ) -> "MLForecast":
        self._check_fitted()
        ts = self.ts._clone_warm(df)
        unseen = [c for c in ts.features_order_ if c not in self.ts.features_order_]
        if unseen:
            raise ValueError(
                f"The following columns weren't seen during training: {unseen}."
            )
        result = None if method is None else self._adapt(df, method)
        out = self._with_ts(ts)
        out.models_ = dict(self.models_)
        out._transfer_ = TransferState(result=result)
        return out

    def _adapt(self, df: DFType, method: TransferMethod) -> TransferResult:
        """Adapt the source calibration to `df`."""
        calibration = self._calibration_
        train_ends = self._train_ends_
        model_names = list(self.models.keys())
        target_col = self.ts.target_col
        if isinstance(method, Recalibration):
            if method.h is not None:
                h = method.h
            elif calibration is not None:
                h = calibration.h
            else:
                raise ValueError(
                    "`Recalibration` requires that the model was fit with "
                    "`prediction_intervals=PredictionIntervals(...)` or an explicit "
                    "`Recalibration(h=...)`."
                )
            n_windows = method.n_windows or (
                calibration.n_windows if calibration is not None else 2
            )
            backtest_results = _frozen_backtest(
                self, df, n_windows, h, method.step_size, train_ends
            )
            residuals = _signed_residuals(backtest_results, model_names, target_col)
            return TransferResult(
                residuals={m: r.reshape(-1, h) for m, r in residuals.items()},
                method=_SignedSplit(),
            )
        if calibration is None:
            raise ValueError(
                f"`{type(method).__name__}` requires that the model was fit with "
                "`prediction_intervals=PredictionIntervals(...)`."
            )
        if isinstance(method, ErrorScaling):
            backtest_results = _frozen_backtest(
                self,
                df,
                method.n_windows or calibration.n_windows,
                calibration.h,
                method.step_size,
                train_ends,
            )
            target = _signed_residuals(backtest_results, model_names, target_col)
            residuals = {}
            for model in model_names:
                src = calibration.residuals[model]
                ratio = _robust_scale_ratio(
                    np.abs(src.ravel(), dtype=np.float64),
                    np.abs(target[model], dtype=np.float64),
                )
                residuals[model] = src * ratio
            return TransferResult(residuals=residuals, method=calibration.method)
        estimator = method.scale_estimator
        raw_target = _raw_series_scales(
            df, self.ts.id_col, self.ts.time_col, target_col, (estimator,)
        )
        target_scales = _floor_series_scales(raw_target[estimator], floor_factor=1e-3)
        source_scales = _floor_series_scales(
            calibration.source_scales[estimator],
            floor_factor=1e-3,
            kind="Training series",
        )
        inv_scales = 1.0 / np.array([source_scales[uid] for uid in calibration.uids])
        return TransferResult(
            residuals={
                m: r * inv_scales[:, None, None]
                for m, r in calibration.residuals.items()
            },
            method=calibration.method,
            target_scales=target_scales,
        )

    @_stage("predict")
    def predict(
        self,
        h: int,
        before_predict_callback: Optional[Callable] = None,
        after_predict_callback: Optional[Callable] = None,
        level: Optional[List[Union[int, float]]] = None,
        X_df: Optional[DFType] = None,
        ids: Optional[List[str]] = None,
    ) -> DFType:
        """Compute the predictions for the next `h` steps.

        To forecast other series with the trained models use `transfer`.

        Args:
            h (int): Number of periods to predict.
            before_predict_callback (callable, optional): Function to call on the features before computing the predictions. This function will take the input dataframe that will be passed to the model for predicting and should return a dataframe with the same structure. The series identifier is on the index. Defaults to None.
            after_predict_callback (callable, optional): Function to call on the predictions before updating the targets. This function will take a pandas Series with the predictions and should return another one with the same structure. The series identifier is on the index. Defaults to None.
            level (list of ints or floats, optional): Confidence levels between 0 and 100 for prediction intervals. Defaults to None.
            X_df (pandas or polars DataFrame, optional): Dataframe with the future exogenous features. Should have the id column and the time column. Defaults to None.
            ids (list of str, optional): List with subset of ids seen during training for which the forecasts should be computed. Defaults to None.

        Returns:
            pandas or polars DataFrame: Predictions for each serie and timestep, with one column per model.
        """
        self._check_fitted()
        state = self._transfer_
        if level is not None and state is not None and state.result is None:
            raise ValueError(
                "This transferred model has no prediction intervals for its "
                "current series. Call `transfer(df, method)` with a `Recalibration`, "
                "`ErrorScaling` or `ScaleAlignment` method to compute them."
            )
        forecasts = self.ts.predict(
            models=self.models_,
            horizon=h,
            before_predict_callback=before_predict_callback,
            after_predict_callback=after_predict_callback,
            X_df=X_df,
            ids=ids,
            model_span=lambda name, model: _span(
                self, "predict_model", name=name, model=model
            ),
        )
        if level is not None:
            if state is not None:
                assert state.result is not None
                forecasts = self._add_intervals_from_transfer(
                    forecasts, state.result, level, h
                )
            elif self._calibration_ is None:
                warn_msg = (
                    "Please rerun the `fit` method passing a proper value "
                    "to prediction intervals to compute them."
                )
                _warn(warn_msg)
            else:
                forecasts = self._add_intervals_from_fit(forecasts, level, h)
        return forecasts

    def _series_ids(
        self, forecasts: DFType, h: int, cs_h: int
    ) -> Tuple[List[Any], int]:
        """Ids of the series in `forecasts` and their number of consecutive rows each."""
        ids = nw.from_native(forecasts[self.ts.id_col], series_only=True)
        uids = ids.unique(maintain_order=True).to_list()
        n_steps = len(ids) // max(len(uids), 1)
        if len(uids) * n_steps != len(ids) or (n_steps != h and cs_h != 1):
            raise ValueError(
                "Prediction intervals require a forecast for every step of the "
                "horizon, which models trained only for some `horizons` don't produce. "
                "Calibrate with `PredictionIntervals(h=1)` for intervals of constant width."
            )
        return uids, n_steps

    def _add_intervals_from_transfer(
        self,
        forecasts: DFType,
        result: TransferResult,
        level: List[Union[int, float]],
        h: int,
    ) -> DFType:
        fix_h = (
            "pass `Recalibration(h=h)` to `transfer`" if result.signed else _REFIT_FIX_H
        )
        _check_scores_horizon(result.h, h, fix_h)
        ids, n_steps = self._series_ids(forecasts, h, result.h)
        scales = None
        if result.target_scales is not None:
            missing = [uid for uid in ids if uid not in result.target_scales]
            if missing:
                raise ValueError(
                    f"Series {missing} were added after `transfer`, so they "
                    "have no scale estimate. Call `transfer` with their "
                    "history to compute their prediction intervals."
                )
            scales = np.array([result.target_scales[uid] for uid in ids])[:, None]
        quantiles = interval_quantiles(level)
        forecasts = ufp.copy_if_pandas(forecasts, deep=False)
        for model in self.models:
            # the residuals are pooled over the calibration set, so the
            # offsets from the point forecast are the same for every series
            residuals = result.residuals[model]
            offsets = _offsets(
                result.method,
                residuals.reshape(1, -1, residuals.shape[-1]),
                quantiles,
                n_steps,
            )
            if result.signed:
                _warn_biased(offsets[:, 0], level)
            mean = forecasts[model].to_numpy().reshape(len(ids), n_steps)
            if scales is not None:
                offsets = offsets * scales
            bounds = offsets + mean
            forecasts = _assign_bounds(forecasts, model, level, bounds)
        return forecasts

    def _add_intervals_from_fit(
        self,
        forecasts: DFType,
        level: List[Union[int, float]],
        h: int,
    ) -> DFType:
        calibration = self._calibration_
        assert calibration is not None
        _check_scores_horizon(calibration.h, h, _REFIT_FIX_H)
        ids, n_steps = self._series_ids(forecasts, h, calibration.h)
        idxs = pd.Index(calibration.uids).get_indexer(ids)
        if (idxs < 0).any():
            missing = [uid for uid, i in zip(ids, idxs) if i < 0]
            raise ValueError(
                "Prediction intervals are only available for series seen during "
                f"interval calibration. Missing ids: {missing}."
            )
        same_order = (
            idxs.size == len(calibration.uids) and (idxs == np.arange(idxs.size)).all()
        )
        quantiles = interval_quantiles(level)
        forecasts = ufp.copy_if_pandas(forecasts, deep=False)
        for model in self.models:
            residuals = calibration.residuals[model]
            if residuals.shape[-1] != 1:
                residuals = residuals[..., :n_steps]
            if not same_order:
                residuals = residuals[idxs]
            mean = forecasts[model].to_numpy().reshape(len(ids), n_steps)
            offsets = _offsets(calibration.method, residuals, quantiles, n_steps)
            bounds = offsets + mean
            forecasts = _assign_bounds(forecasts, model, level, bounds)
        return forecasts

    def _add_intervals_to_calibrated(
        self, forecasts: DFType, level: List[Union[int, float]], h: int
    ) -> Tuple[DFType, List[Any]]:
        """Add the fit's intervals to the series it calibrated, leave the rest missing.

        Also returns the ids of the series without intervals."""
        assert self._calibration_ is not None
        id_col = self.ts.id_col
        calibrated = ufp.is_in(forecasts[id_col], self._calibration_.uids)
        seen = ufp.filter_with_mask(forecasts, calibrated)
        seen = self._add_intervals_from_fit(seen, level, h)
        unseen = ufp.filter_with_mask(forecasts, ~calibrated)
        unseen_ids = nw.from_native(unseen[id_col], series_only=True)
        out = nw.concat([nw.from_native(seen), nw.from_native(unseen)], how="diagonal")
        return out.to_native(), unseen_ids.unique(maintain_order=True).to_list()

    @_stage("cross_validation")
    def cross_validation(
        self,
        df: DFType,
        n_windows: int,
        h: int,
        *,
        id_col: str = "unique_id",
        time_col: str = "ds",
        target_col: str = "y",
        step_size: Optional[int] = None,
        static_features: Optional[List[str]] = None,
        dropna: bool = True,
        keep_last_n: Optional[int] = None,
        refit: Union[bool, int] = True,
        horizons: Union[int, List[int], None] = None,
        horizon_features: Union[Dict[int, List[str]], List[str], None] = None,
        before_predict_callback: Optional[Callable] = None,
        after_predict_callback: Optional[Callable] = None,
        prediction_intervals: Optional[PredictionIntervals] = None,
        level: Optional[List[Union[int, float]]] = None,
        input_size: Optional[int] = None,
        fitted: bool = False,
        as_numpy: bool = False,
        weight_col: Optional[str] = None,
        validate_data: bool = True,
        non_feature_cols: Optional[List[str]] = None,
    ) -> DFType:
        """Perform time series cross validation.
        Creates `n_windows` splits where each window has `h` test periods,
        trains the models, computes the predictions and merges the actuals.

        Args:
            df (pandas or polars DataFrame): Series data in long format.
            n_windows (int): Number of windows to evaluate.
            h (int): Forecast horizon.
            id_col (str): Column that identifies each serie. Defaults to 'unique_id'.
            time_col (str): Column that identifies each timestep, its values can be timestamps or integers. Defaults to 'ds'.
            target_col (str): Column that contains the target. Defaults to 'y'.
            step_size (int, optional): Step size between each cross validation window. If None it will be equal to `h`. Defaults to None.
            static_features (list of str, optional): Names of the columns that are constant for each serie, whether or not they are features. Their values are repeated when forecasting. Other columns are dynamic and must be provided in `X_df` when predicting. Defaults to None (no static features).
            dropna (bool): Drop rows with missing values produced by the transformations. Defaults to True.
            keep_last_n (int, optional): Keep only these many records from each serie for the forecasting step. Can save time and memory if your features allow it. Pooled lag transforms (global_/bucket_by) with a window wider than this keep that wider window instead, since their shared aggregates have no per-series buffer to trim below it. Defaults to None.
            horizons (int or list of int, optional): Train one model per horizon instead of a recursive model. An int trains models for horizons 1 to `horizons`, a list trains models only for those horizons (1-indexed), e.g. `[7, 14]`. Defaults to None.
            horizon_features (dict of int to list of str or list of str, optional): Horizon-specific dynamic exogenous features.
                A dict explicitly maps 1-indexed horizons to columns. A list holds templates with exactly one '{h}' placeholder (1-indexed), e.g. ['feature_h{h}'].
                Only supported when using `horizons`. Defaults to None.
            refit (bool or int): Retrain model for each cross validation window. If False, the models are trained at the beginning and then used to predict each window. If positive int, the models are retrained every `refit` windows. The windows that aren't retrained use the prediction intervals of the last fit. Defaults to True.
            before_predict_callback (callable, optional): Function to call on the features before computing the predictions. This function will take the input dataframe that will be passed to the model for predicting and should return a dataframe with the same structure. The series identifier is on the index. Defaults to None.
            after_predict_callback (callable, optional): Function to call on the predictions before updating the targets. This function will take a pandas Series with the predictions and should return another one with the same structure. The series identifier is on the index. Defaults to None.
            prediction_intervals (PredictionIntervals, optional): Configuration to calibrate prediction intervals (Conformal Prediction). Defaults to None.
            level (list of ints or floats, optional): Confidence levels between 0 and 100 for prediction intervals. Defaults to None.
            input_size (int, optional): Maximum training samples per serie in each window. If None, will use an expanding window. Defaults to None.
            fitted (bool): Store the in-sample predictions. Defaults to False.
            as_numpy (bool): Cast features to numpy array. Defaults to False.
            weight_col (str, optional): Column that contains the sample weights. Defaults to None.
            validate_data (bool): Run data quality validations on the full dataset before cross-validation. Warns about missing dates and raises on duplicate rows. Defaults to True.
            non_feature_cols (list of str, optional): Columns of the data that aren't passed to the models, e.g. `bucket_by` columns that should only define the buckets of pooled lag transforms. `bucket_by` columns that change over time are still required in `X_df` and in `update`. Not remembered between calls: pass it again to `cross_validation` or a later `fit`. Defaults to None (every column is a feature).

        Returns:
            pandas or polars DataFrame: Predictions for each window with the series id, timestamp, last train date, target value and predictions from each model.
        """
        _validate_no_null_times(df, time_col)
        # Run data validations once on full dataset if requested
        if validate_data:
            self._validate_data(df, id_col, time_col)
        horizons = _validate_horizons(horizons)

        if prediction_intervals is not None and prediction_intervals.h is None:
            prediction_intervals = dataclasses.replace(prediction_intervals, h=h)
        results = []
        cv_models = []
        cv_fitted_values = []
        uncalibrated: Dict[Any, None] = {}
        splits = ufp.backtest_splits(
            df,
            n_windows=n_windows,
            h=h,
            id_col=id_col,
            time_col=time_col,
            freq=self.freq,
            step_size=step_size,
            input_size=input_size,
        )
        for i_window, (cutoffs, train, valid) in enumerate(splits):
            with _span(self, "cv_window", i_window=i_window, cutoffs=cutoffs) as span:
                should_fit = i_window == 0 or (refit > 0 and i_window % refit == 0)
                if should_fit:
                    with warnings.catch_warnings():
                        warnings.filterwarnings(
                            "ignore",
                            message="Pooled.*validate_data",
                            category=UserWarning,
                        )
                        self.fit(
                            train,
                            id_col=id_col,
                            time_col=time_col,
                            target_col=target_col,
                            static_features=static_features,
                            non_feature_cols=non_feature_cols,
                            dropna=dropna,
                            keep_last_n=keep_last_n,
                            horizons=horizons,
                            horizon_features=horizon_features,
                            prediction_intervals=prediction_intervals,
                            fitted=fitted,
                            as_numpy=as_numpy,
                            weight_col=weight_col,
                            validate_data=False,
                        )
                    cv_models.append(self.models_)
                    if fitted:
                        cv_fitted_values.append(
                            ufp.assign_columns(
                                self.fcst_fitted_values_, "fold", i_window
                            )
                        )
                if fitted and not should_fit:
                    if self.ts.target_transforms is not None:
                        for tfm in self.ts.target_transforms:
                            if hasattr(tfm, "store_fitted"):
                                tfm.store_fitted = True
                    with warnings.catch_warnings():
                        warnings.filterwarnings(
                            "ignore",
                            message="Pooled.*validate_data",
                            category=UserWarning,
                        )
                        prep = self.preprocess(
                            train,
                            id_col=id_col,
                            time_col=time_col,
                            target_col=target_col,
                            static_features=static_features,
                            non_feature_cols=non_feature_cols,
                            dropna=dropna,
                            keep_last_n=keep_last_n,
                            horizons=horizons,
                            horizon_features=horizon_features,
                            return_X_y=False,
                            as_numpy=as_numpy,
                            weight_col=weight_col,
                            validate_data=False,
                        )
                    assert not isinstance(prep, tuple)
                    if horizons is not None:
                        fitted_values = self._compute_direct_fitted_values(prep, train)
                    else:
                        base = prep[[id_col, time_col]]
                        train_X, train_y = self._extract_X_y(
                            prep, target_col, weight_col
                        )
                        if as_numpy:
                            train_X = ufp.to_numpy(train_X)
                        fitted_values = self._compute_fitted_values(
                            base=base,
                            X=train_X,
                            y=train_y,
                            id_col=id_col,
                            time_col=time_col,
                            target_col=target_col,
                        )
                    del prep
                    fitted_values = ufp.assign_columns(fitted_values, "fold", i_window)
                    cv_fitted_values.append(fitted_values)
                X_df = self.ts._future_inputs(valid)
                if should_fit:
                    fcst = self
                else:
                    fcst = self._with_ts(self.ts._clone_warm(train))
                frozen_intervals = (
                    not should_fit
                    and level is not None
                    and self._calibration_ is not None
                )
                with warnings.catch_warnings():
                    if not should_fit:
                        # the window that was fit already emitted these warnings
                        for message in (
                            "Prediction intervals are calculated using 1-step",
                            "Please rerun the `fit` method",
                        ):
                            warnings.filterwarnings(
                                "ignore", message=message, category=UserWarning
                            )
                    y_pred = fcst.predict(
                        h=h,
                        before_predict_callback=before_predict_callback,
                        after_predict_callback=after_predict_callback,
                        level=None if frozen_intervals else level,
                        X_df=X_df,
                    )
                    if frozen_intervals:
                        assert level is not None
                        y_pred, unseen_ids = fcst._add_intervals_to_calibrated(
                            y_pred, level, h
                        )
                        uncalibrated.update(dict.fromkeys(unseen_ids))
                y_pred = ufp.join(y_pred, cutoffs, on=id_col, how="left")
                result = ufp.join(
                    valid[[id_col, time_col, target_col]],
                    y_pred,
                    on=[id_col, time_col],
                )
                sort_idxs = ufp.maybe_compute_sort_indices(result, id_col, time_col)
                if sort_idxs is not None:
                    result = ufp.take_rows(result, sort_idxs)
                # direct models only predict the trained horizons up to h
                n_steps = h if horizons is None else sum(x <= h for x in horizons)
                if n_steps == h:
                    expected_rows = valid.shape[0]
                else:
                    n_series = nw.from_native(
                        valid[id_col], series_only=True
                    ).n_unique()
                    expected_rows = n_series * n_steps
                if result.shape[0] < expected_rows:
                    raise ValueError(
                        "Cross validation result produced less results than expected. "
                        "Please verify that the frequency set on the MLForecast constructor matches your series' "
                        "and that there aren't any missing periods."
                    )
                span.result = result
            results.append(result)
        if uncalibrated:
            _warn(
                "The prediction intervals of the windows that aren't refit use the "
                "conformity scores of the last fit, which didn't calibrate series "
                f"{list(uncalibrated)}. Their intervals are missing."
            )
        del self.models_
        self.cv_models_ = cv_models
        self.cv_fitted_values_ = cv_fitted_values
        out = ufp.vertical_concat(results, match_categories=False)
        out = ufp.drop_index_if_pandas(out)
        first_out_cols = [id_col, time_col, "cutoff", target_col]
        remaining_cols = [c for c in out.columns if c not in first_out_cols]
        return out[first_out_cols + remaining_cols]

    def cross_validation_fitted_values(self):
        if not getattr(self, "cv_fitted_values_", []):
            raise ValueError("Please run cross_validation with fitted=True first.")
        out = ufp.vertical_concat(self.cv_fitted_values_, match_categories=False)
        first_out_cols = [self.ts.id_col, self.ts.time_col, "fold", self.ts.target_col]
        remaining_cols = [c for c in out.columns if c not in first_out_cols]
        out = ufp.drop_index_if_pandas(out)
        return out[first_out_cols + remaining_cols]

    def save(self, path: Union[str, Path]) -> None:
        """Save forecast object

        Args:
            path (str or pathlib.Path): Directory where artifacts will be stored.
        """
        self.ts.save(f"{path}/ts.pkl")
        with fsspec.open(f"{path}/models.pkl", "wb") as f:
            cloudpickle.dump(self.models_, f)
        with fsspec.open(f"{path}/intervals.pkl", "wb") as f:
            cloudpickle.dump(
                {
                    "settings": self.prediction_intervals,
                    "calibration": self._calibration_,
                    "train_ends": self._train_ends_,
                    "transfer": self._transfer_,
                },
                f,
            )

    @staticmethod
    def load(path: Union[str, Path]) -> "MLForecast":
        """Load forecast object

        Args:
            path (str or pathlib.Path): Directory with saved artifacts.
        """
        ts = TimeSeries.load(f"{path}/ts.pkl")
        with fsspec.open(f"{path}/models.pkl", "rb") as f:
            models = cloudpickle.load(f)
        try:
            with fsspec.open(f"{path}/intervals.pkl", "rb") as f:
                intervals = cloudpickle.load(f)
        except FileNotFoundError:
            intervals = {}
        if "train_ends" not in intervals:
            raise ValueError(
                f"{path} was saved by an older version of mlforecast. Refit the "
                "model and save it again."
            )
        return MLForecast._from_ts(
            ts,
            models=models,
            models_=models,
            prediction_intervals=intervals["settings"],
            calibration=intervals["calibration"],
            train_ends=intervals["train_ends"],
            transfer_=intervals["transfer"],
        )

    def update(self, df: DataFrame, validate_new_data: bool = False) -> None:
        """Update the values of the stored series.

        Args:
            df (pandas or polars DataFrame): Dataframe with new observations.
            validate_new_data (bool): If True, validate continuity, start dates, and frequency.
        """
        self.ts.update(df, validate_new_data)
