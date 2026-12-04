"""Outputs recorded before the 2.0 refactor, which must keep producing them.

The files in tests/golden were generated from main before the refactor. Any
intended change to them has to be documented in the 2.0 migration guide.

    MLF_UPDATE_GOLDEN=1 pytest tests/test_golden.py --no-cov   # rewrite the files
"""

import os
from pathlib import Path

import pandas as pd
import polars as pl
import pytest
from polars.testing import assert_frame_equal as pl_assert_frame_equal
from sklearn.linear_model import LinearRegression, Ridge
from utilsforecast.data import generate_series

from mlforecast import MLForecast
from mlforecast.lag_transforms import ExpandingMean, RollingMean
from mlforecast.target_transforms import Differences, LocalStandardScaler
from mlforecast.utils import PredictionIntervals

GOLDEN_DIR = Path(__file__).parent / "golden"
UPDATE = os.environ.get("MLF_UPDATE_GOLDEN") == "1"
H = 7
LEVEL = [80, 95]
STATICS = ["static_0", "static_1"]


def _series(engine="pandas"):
    # stored, so a change in the generator can't pass for a change in mlforecast
    path = GOLDEN_DIR / "input.parquet"
    if not path.exists():
        df = generate_series(
            n_series=5, freq="D", min_length=60, max_length=100, n_static_features=2
        )
        df["unique_id"] = "id_" + df["unique_id"].astype(str)
        df["price"] = df["ds"].dt.day.astype("float64")
        df.to_parquet(path, index=False)
    df = pd.read_parquet(path)
    return pl.from_pandas(df) if engine == "polars" else df


def _future(fcst):
    future = fcst.make_future_dataframe(h=H)
    if isinstance(future, pl.DataFrame):
        return future.with_columns(price=pl.col("ds").dt.day().cast(pl.Float64))
    future["price"] = future["ds"].dt.day.astype("float64")
    return future


def _make(freq="D", date_features=("dayofweek", "month"), **kwargs):
    return MLForecast(
        models={"lr": LinearRegression(), "ridge": Ridge()},
        freq=freq,
        lags=[1, 7],
        lag_transforms={1: [ExpandingMean(), RollingMean(7)], 7: [RollingMean(7)]},
        date_features=list(date_features),
        **kwargs,
    )


def _recursive():
    df = _series()
    fcst = _make(target_transforms=[Differences([1]), LocalStandardScaler()])
    fcst.fit(
        df,
        static_features=STATICS,
        fitted=True,
        prediction_intervals=PredictionIntervals(n_windows=3, h=H),
    )
    out = {
        "predict": fcst.predict(h=H, X_df=_future(fcst), level=LEVEL),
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


def _direct():
    df = _series()
    fcst = _make(target_transforms=[Differences([1])])
    intervals = PredictionIntervals(n_windows=2, h=H, method="conformal_error")
    fcst.fit(
        df,
        static_features=STATICS,
        max_horizon=H,
        prediction_intervals=intervals,
    )
    out = {"predict": fcst.predict(h=H, X_df=_future(fcst), level=[90])}
    out["cv"] = fcst.cross_validation(
        df,
        n_windows=2,
        h=H,
        step_size=3,
        refit=False,
        static_features=STATICS,
        max_horizon=H,
        prediction_intervals=intervals,
        level=[90],
    )
    return out


def _polars():
    df = _series("polars")
    fcst = _make(
        freq="1d",
        date_features=["weekday", "month"],
        target_transforms=[Differences([1]), LocalStandardScaler()],
    )
    fcst.fit(
        df,
        static_features=STATICS,
        fitted=True,
        prediction_intervals=PredictionIntervals(n_windows=2, h=H),
    )
    out = {
        "predict": fcst.predict(h=H, X_df=_future(fcst), level=LEVEL),
        "fitted": fcst.forecast_fitted_values(),
    }
    out["cv"] = fcst.cross_validation(
        df, n_windows=2, h=H, static_features=STATICS, fitted=True
    )
    out["cv_fitted"] = fcst.cross_validation_fitted_values()
    return out


SCENARIOS = {"recursive": _recursive, "direct": _direct, "polars": _polars}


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
