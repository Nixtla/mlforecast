"""Outputs recorded before the 2.0 refactor, which must keep producing them.

The files in tests/golden were generated from main before the refactor. Any
intended change to them has to be documented in the 2.0 migration guide.

    MLF_UPDATE_GOLDEN=1 pytest tests/test_golden.py --no-cov   # rewrite the files
"""

import os
from functools import partial
from pathlib import Path

import pandas as pd
import polars as pl
import pytest
from polars.testing import assert_frame_equal as pl_assert_frame_equal
from sklearn.linear_model import LinearRegression, Ridge
from utilsforecast.data import generate_series
from utilsforecast.feature_engineering import time_features

from mlforecast import MLForecast
from mlforecast.lag_transforms import ExpandingMean, RollingMean
from mlforecast.target_transforms import Differences, LocalStandardScaler
from mlforecast.utils import PredictionIntervals

GOLDEN_DIR = Path(__file__).parent / "golden"
UPDATE = os.environ.get("MLF_UPDATE_GOLDEN") == "1"
H = 7
LEVEL = [80, 95]
STATICS = ["static_0", "static_1"]
FREQ = {"pandas": "D", "polars": "1d"}


def _series(engine="pandas"):
    # stored, so a change in utilsforecast can't pass for a change in mlforecast
    paths = [GOLDEN_DIR / "input.parquet", GOLDEN_DIR / "future.parquet"]
    if not all(path.exists() for path in paths):
        df = generate_series(
            n_series=5, freq="D", min_length=60, max_length=100, n_static_features=2
        )
        df["unique_id"] = "id_" + df["unique_id"].astype(str)
        # day of month as a future exogenous feature
        frames = time_features(df, freq="D", features=["day"], h=H)
        for frame, path in zip(frames, paths):
            frame.to_parquet(path, index=False)
    frames = [pd.read_parquet(path) for path in paths]
    if engine == "polars":
        frames = [pl.from_pandas(frame) for frame in frames]
    return frames


def _make(engine="pandas", **kwargs):
    return MLForecast(
        models={"lr": LinearRegression(), "ridge": Ridge()},
        freq=FREQ[engine],
        lags=[1, 7],
        lag_transforms={1: [ExpandingMean(), RollingMean(7)], 7: [RollingMean(7)]},
        date_features=["weekday" if engine == "polars" else "dayofweek", "month"],
        **kwargs,
    )


def _recursive():
    df, future = _series()
    fcst = _make(target_transforms=[Differences([1]), LocalStandardScaler()])
    fcst.fit(
        df,
        static_features=STATICS,
        fitted=True,
        prediction_intervals=PredictionIntervals(n_windows=3, h=H),
    )
    out = {
        "predict": fcst.predict(h=H, X_df=future, level=LEVEL),
        "fitted": fcst.forecast_fitted_values(level=LEVEL),
    }
    out["cv"] = fcst.cross_validation(
        df,
        n_windows=3,
        h=H,
        static_features=STATICS,
        fitted=True,
        prediction_intervals=PredictionIntervals(n_windows=2, h=H),
        level=LEVEL,
    )
    out["cv_fitted"] = fcst.cross_validation_fitted_values()
    return out


def _direct(engine="pandas"):
    df, future = _series(engine)
    fcst = _make(engine, target_transforms=[Differences([1])])
    intervals = PredictionIntervals(n_windows=2, h=H, method="conformal_error")
    fcst.fit(
        df,
        static_features=STATICS,
        max_horizon=H,
        fitted=True,
        prediction_intervals=intervals,
    )
    out = {
        "predict": fcst.predict(h=H, X_df=future, level=[90]),
        "fitted": fcst.forecast_fitted_values(h=H),
    }
    out["cv"] = fcst.cross_validation(
        df,
        n_windows=2,
        h=H,
        step_size=3,
        refit=False,
        static_features=STATICS,
        max_horizon=H,
        fitted=True,
        prediction_intervals=intervals,
        level=[90],
    )
    out["cv_fitted"] = fcst.cross_validation_fitted_values()
    return out


def _polars():
    df, future = _series("polars")
    fcst = _make(
        "polars",
        target_transforms=[Differences([1]), LocalStandardScaler()],
    )
    fcst.fit(
        df,
        static_features=STATICS,
        fitted=True,
        prediction_intervals=PredictionIntervals(n_windows=2, h=H),
    )
    out = {
        "predict": fcst.predict(h=H, X_df=future, level=LEVEL),
        "fitted": fcst.forecast_fitted_values(level=LEVEL),
    }
    out["cv"] = fcst.cross_validation(
        df,
        n_windows=2,
        h=H,
        static_features=STATICS,
        fitted=True,
        prediction_intervals=PredictionIntervals(n_windows=2, h=H),
        level=LEVEL,
    )
    out["cv_fitted"] = fcst.cross_validation_fitted_values()
    return out


SCENARIOS = {
    "recursive": _recursive,
    "direct": _direct,
    "polars": _polars,
    "polars_direct": partial(_direct, "polars"),
}


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_golden(scenario):
    outputs = SCENARIOS[scenario]()
    for name, result in outputs.items():
        path = GOLDEN_DIR / f"{scenario}_{name}.parquet"
        if isinstance(result, pl.DataFrame):
            if UPDATE:
                result.write_parquet(path)
            pl_assert_frame_equal(result, pl.read_parquet(path), rtol=1e-6)
        else:
            if UPDATE:
                result.to_parquet(path, index=False)
            expected = pd.read_parquet(path)
            pd.testing.assert_frame_equal(result, expected, rtol=1e-6)
