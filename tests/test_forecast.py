import pickle
import tempfile
import warnings
from functools import partial
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import pytest
import utilsforecast.processing as ufp
import xgboost as xgb
from sklearn import set_config
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from utilsforecast.feature_engineering import fourier, time_features
from utilsforecast.processing import match_if_categorical

from mlforecast import MLForecast
from mlforecast.lag_transforms import (
    ExpandingMean,
    ExponentiallyWeightedMean,
    RollingMean,
)
from mlforecast.lgb_cv import LightGBMCV
from mlforecast.target_transforms import (
    AutoDifferences,
    Differences,
    LocalStandardScaler,
)
from mlforecast.utils import (
    PredictionIntervals,
    Recalibration,
    generate_daily_series,
    generate_prices_for_series,
    generate_series,
)

set_config(display="text")
warnings.simplefilter("ignore", UserWarning)


@pytest.fixture
def fcst():
    """Main forecast object for testing."""
    # train, valid = setup_forecast_data
    fcst = MLForecast(
        models=LinearRegression(),
        freq=1,
        lags=[24 * (i + 1) for i in range(7)],
        lag_transforms={
            48: [ExponentiallyWeightedMean(alpha=0.3)],
        },
        num_threads=1,
        target_transforms=[Differences([24])],
    )
    return fcst


@pytest.fixture
def fcst2():
    """Secondary forecast object with additional transforms for testing."""
    # train, valid = setup_forecast_data
    fcst2 = MLForecast(
        models=lgb.LGBMRegressor(random_state=0, verbosity=-1),
        freq=1,
        lags=[24 * (i + 1) for i in range(7)],
        lag_transforms={
            48: [ExponentiallyWeightedMean(alpha=0.3)],
        },
        num_threads=1,
        target_transforms=[Differences([24]), LocalStandardScaler()],
    )
    return fcst2


@pytest.fixture
def fitted_fcst(fcst, setup_forecast_data):
    """Pre-fitted forecast object for tests that need fitted models."""
    df, train, _ = setup_forecast_data
    fcst.fit(train, fitted=True)
    return fcst


@pytest.fixture
def predictions(fitted_fcst):
    """Predictions from the fitted forecast object."""
    # train, valid = setup_forecast_data
    horizon = 48
    return fitted_fcst.predict(horizon)


def test_missing_future(fcst, setup_forecast_data):
    df, train, _ = setup_forecast_data
    train2 = train.copy()
    train2["weight"] = np.random.default_rng(seed=0).random(train2.shape[0])
    fcst.fit(train2, weight_col="weight", as_numpy=True).predict(5)
    fcst.cross_validation(train2, n_windows=2, h=5, weight_col="weight", as_numpy=True)
    fcst.fit(train, fitted=True)
    expected_future = fcst.make_future_dataframe(h=1)

    missing_future = fcst.get_missing_future(h=1, X_df=expected_future.head(2))
    pd.testing.assert_frame_equal(
        missing_future, expected_future.tail(2).reset_index(drop=True)
    )


# check that the fitted target from the fitted_values matches the original target after applying the transformation
def test_fitted_target(fcst2, setup_forecast_data):
    df, train, valid = setup_forecast_data
    fcst2.fit(train, fitted=True)
    fitted_vals = fcst2.forecast_fitted_values()
    train_restored = train.merge(
        fitted_vals.drop(columns="LGBMRegressor"),
        on=["unique_id", "ds"],
        suffixes=("_expected", "_actual"),
    )
    np.testing.assert_allclose(
        train_restored["y_expected"].values,
        train_restored["y_actual"].values,
    )

    # check fitted + direct models
    max_horizon = 7
    fcst2.fit(train, fitted=True, horizons=max_horizon)
    default_direct_fitted_values = fcst2.forecast_fitted_values()
    assert default_direct_fitted_values["h"].eq(1).all()
    max_horizon_fitted_values = pd.concat(
        [
            fcst2.forecast_fitted_values(h=horizon_idx)
            for horizon_idx in range(1, max_horizon + 1)
        ],
        ignore_index=True,
    )
    # h is 1 to the largest horizon
    np.testing.assert_equal(
        np.sort(max_horizon_fitted_values["h"].unique()),
        np.arange(1, max_horizon + 1),
    )
    # predictions for the first horizon are equal to the recursive
    pd.testing.assert_frame_equal(
        fitted_vals.reset_index(drop=True),
        max_horizon_fitted_values[max_horizon_fitted_values["h"] == 1].reset_index(
            drop=True
        ),
    )
    # restored values match
    xx = (
        max_horizon_fitted_values[lambda x: x["unique_id"].eq("H413")]
        .pivot_table(index=["unique_id", "ds"], columns="h", values="y")
        .loc["H413"]
    )
    first_ds = xx.index.min()
    last_ds = xx.index.max()
    for h in range(1, max_horizon):
        np.testing.assert_allclose(
            xx.loc[first_ds + h :, 1].values,
            xx.loc[: last_ds - h, h + 1].values,
        )


def test_recursive_forecast_fitted_values_on_demand_h():
    df = generate_daily_series(2, min_length=50, max_length=50)
    fcst = MLForecast(
        models=LinearRegression(),
        freq="D",
        lags=[1, 7],
    )
    fcst.fit(df, fitted=True, static_features=[])

    fitted_h1 = fcst.forecast_fitted_values()
    fitted_h3 = fcst.forecast_fitted_values(h=3)

    assert "h" in fitted_h1.columns
    assert "h" in fitted_h3.columns
    assert fitted_h1["h"].eq(1).all()
    assert fitted_h3["h"].eq(3).all()
    assert fitted_h3.shape[0] < fitted_h1.shape[0]

    assert np.isfinite(fitted_h1["LinearRegression"].to_numpy()).all()
    assert np.isfinite(fitted_h3["LinearRegression"].to_numpy()).all()
    overlap = fitted_h1[["unique_id", "ds", "LinearRegression"]].merge(
        fitted_h3[["unique_id", "ds", "LinearRegression"]],
        on=["unique_id", "ds"],
        suffixes=("_h1", "_h3"),
    )
    assert len(overlap) > 0
    assert not np.allclose(
        overlap["LinearRegression_h1"], overlap["LinearRegression_h3"]
    )


def test_recursive_forecast_fitted_values_on_demand_h_matches_slow_baseline():
    h = 3
    df = generate_daily_series(2, min_length=40, max_length=40)
    df["x"] = np.linspace(0.0, 1.0, len(df))
    fcst = MLForecast(
        models=LinearRegression(),
        freq="D",
        lags=[1, 7],
        lag_transforms={1: [RollingMean(3)]},
    )
    fcst.fit(df, fitted=True, static_features=[])

    fast = (
        fcst.forecast_fitted_values(h=h)
        .sort_values(["unique_id", "ds"])
        .reset_index(drop=True)
    )

    train_pd = df.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    one_step_pd = fcst.fcst_fitted_values_[["unique_id", "ds"]].copy()
    valid_one_step_times = {
        uid: set(group["ds"].tolist())
        for uid, group in one_step_pd.groupby("unique_id", observed=True)
    }
    static = [c for c in fcst.ts.static_features_.columns if c != "unique_id"]
    exclude = {"unique_id", "ds", "y", *static}
    if fcst.ts.weight_col is not None:
        exclude.add(fcst.ts.weight_col)
    dynamic = [c for c in train_pd.columns if c not in exclude]

    rows = []
    for uid, group in train_pd.groupby("unique_id", observed=True):
        group = group.sort_values("ds").reset_index(drop=True)
        valid_uid_times = valid_one_step_times.get(uid, set())
        for target_idx in range(h - 1, len(group)):
            origin_idx = target_idx - h
            if origin_idx < 0:
                continue
            hist = group.iloc[: origin_idx + 1]
            future = group.iloc[origin_idx + 1 : origin_idx + h + 1]
            if future.shape[0] < h:
                continue
            if future.iloc[0]["ds"] not in valid_uid_times:
                continue
            X_df = future[["unique_id", "ds", *dynamic]] if dynamic else None
            preds = fcst.transfer(hist).predict(h=h, X_df=X_df)
            pred_last = preds.iloc[-1]
            rows.append(
                {
                    "unique_id": group.iloc[target_idx]["unique_id"],
                    "ds": group.iloc[target_idx]["ds"],
                    "y": group.iloc[target_idx]["y"],
                    "LinearRegression": pred_last["LinearRegression"],
                    "h": h,
                }
            )
    expected = (
        pd.DataFrame(rows)
        .astype({"unique_id": df["unique_id"].dtype})
        .sort_values(["unique_id", "ds"])
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(fast, expected)


def test_recursive_forecast_fitted_values_on_demand_uses_cached_train_snapshot():
    h = 3
    df = generate_daily_series(2, min_length=40, max_length=40)
    fcst = MLForecast(
        models=LinearRegression(),
        freq="D",
        lags=[1, 7],
    )
    fcst.fit(df, fitted=True, static_features=[])
    before = (
        fcst.forecast_fitted_values(h=h)
        .sort_values(["unique_id", "ds"])
        .reset_index(drop=True)
    )

    # Mutate caller-side dataframe after fit; cached train snapshot should be unaffected.
    df.loc[:, "y"] = df["y"] + 1000
    after = (
        fcst.forecast_fitted_values(h=h)
        .sort_values(["unique_id", "ds"])
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(before, after)


def test_recursive_forecast_fitted_values_on_demand_h_rejects_global_group_tfms():
    df = generate_daily_series(2, min_length=50, max_length=50)
    fcst = MLForecast(
        models=LinearRegression(),
        freq="D",
        lags=[1],
        lag_transforms={1: [RollingMean(2, global_=True)]},
    )
    fcst.fit(df, fitted=True, static_features=[])

    with pytest.raises(ValueError, match="not supported.*bucket_by doesn't include"):
        fcst.forecast_fitted_values(h=2)


def test_recursive_forecast_fitted_values_on_demand_h_with_static_features():
    df = generate_daily_series(
        2,
        min_length=50,
        max_length=50,
        n_static_features=1,
        static_as_categorical=False,
    )
    fcst = MLForecast(
        models=LinearRegression(),
        freq="D",
        lags=[1, 7],
    )
    fcst.fit(df, fitted=True, static_features=["static_0"])

    # Should not raise a KeyError due to missing static columns in hist
    fitted_h3 = fcst.forecast_fitted_values(h=3)
    assert "h" in fitted_h3.columns
    assert fitted_h3["h"].eq(3).all()
    assert np.isfinite(fitted_h3["LinearRegression"].to_numpy()).all()


def test_recursive_forecast_fitted_values_on_demand_h_with_train_df_override():
    h = 3
    df = generate_daily_series(2, min_length=50, max_length=50)
    fcst = MLForecast(
        models=LinearRegression(),
        freq="D",
        lags=[1, 7],
    )
    fcst.fit(df, fitted=True, static_features=[], cache_train_df=False)

    assert not hasattr(fcst, "_fitted_train_df_")
    fitted_h3 = fcst.forecast_fitted_values(h=h, train_df=df)
    assert "h" in fitted_h3.columns
    assert fitted_h3["h"].eq(h).all()
    assert np.isfinite(fitted_h3["LinearRegression"].to_numpy()).all()


def test_recursive_forecast_fitted_values_on_demand_h_requires_train_df_without_cache():
    df = generate_daily_series(2, min_length=50, max_length=50)
    fcst = MLForecast(
        models=LinearRegression(),
        freq="D",
        lags=[1, 7],
    )
    fcst.fit(df, fitted=True, static_features=[], cache_train_df=False)

    with pytest.raises(ValueError, match="Pass `train_df` to `forecast_fitted_values`"):
        fcst.forecast_fitted_values(h=3)


def test_direct_forecast_fitted_values_h_filter():
    df = generate_daily_series(2, min_length=40, max_length=40)
    fcst = MLForecast(
        models=LinearRegression(),
        freq="D",
        lags=[1, 7],
    )
    fcst.fit(df, fitted=True, horizons=3, static_features=[])

    fitted_default = fcst.forecast_fitted_values()
    fitted_h2 = fcst.forecast_fitted_values(h=2)

    assert fitted_default["h"].eq(1).all()
    assert fitted_h2["h"].eq(2).all()
    assert fitted_h2.shape[0] > 0
    with pytest.raises(ValueError, match="No fitted values found for h=4"):
        fcst.forecast_fitted_values(h=4)


def test_direct_forecast_fitted_values_requires_h_metadata():
    df = generate_daily_series(2, min_length=40, max_length=40)
    fcst = MLForecast(
        models=LinearRegression(),
        freq="D",
        lags=[1, 7],
    )
    fcst.fit(df, fitted=True, horizons=3, static_features=[])
    fcst.fcst_fitted_values_ = fcst.fcst_fitted_values_.drop(columns=["h"])

    with pytest.raises(ValueError, match="missing horizon information"):
        fcst.forecast_fitted_values(h=2)


def test_forecast_fitted_values_positional_level_compat():
    df = generate_daily_series(2, min_length=40, max_length=40)
    fcst = MLForecast(
        models=LinearRegression(),
        freq="D",
        lags=[1, 7],
    )
    fcst.fit(df, fitted=True, static_features=[])

    positional = fcst.forecast_fitted_values([80])
    keyword = fcst.forecast_fitted_values(level=[80])

    pd.testing.assert_frame_equal(positional, keyword)


def test_transfer_predict(fitted_fcst, setup_forecast_data, predictions):
    """Test that transfer on the training data reproduces the predictions."""
    df, train, _ = setup_forecast_data
    horizon = 48
    pd.testing.assert_frame_equal(
        fitted_fcst.transfer(train).predict(horizon), predictions
    )


def test_indexed_data_datetime_ds():
    # test indexed data, datetime ds
    fcst_test = MLForecast(
        models=lgb.LGBMRegressor(random_state=0, verbosity=-1),
        freq="D",
        lags=[1],
        num_threads=1,
    )
    df_test = generate_daily_series(1)
    fcst_test.fit(
        df_test,
        # prediction_intervals=PredictionIntervals()
    )
    pred_test = fcst_test.predict(12)
    pred_int_test = fcst_test.predict(12, level=[80, 90])
    # test same structure
    assert pred_test.values.all() == pred_int_test[pred_test.columns].values.all()
    # test monotonicity of intervals
    assert pred_int_test.filter(regex="lo|hi").apply(
        lambda x: x.is_monotonic_increasing, axis=1
    ).sum() == len(pred_int_test)


def namer(tfm, lag, *args):  # noqa
    # transforms namer
    return f"hello_from_{tfm.__class__.__name__.lower()}"


def test_transform_name(setup_forecast_data, fcst, predictions):
    """Test custom lag transform namer and manual model fitting."""
    _, train, _ = setup_forecast_data

    # Test custom transform namer
    fcst2 = MLForecast(
        models=LinearRegression(),
        freq=1,
        lag_transforms={1: [ExpandingMean()]},
        lag_transforms_namer=namer,
    )
    prep = fcst2.preprocess(train)
    assert "hello_from_expandingmean" in prep

    # Test manual model fitting produces same results as regular fitting
    fcst.fit(train, fitted=True)  # Regular fitting

    # Manual fitting
    prep_df = fcst.preprocess(train)
    X, y = prep_df.drop(columns=["unique_id", "ds", "y"]), prep_df["y"]
    fcst.fit_models(X, y)

    horizon = 48
    predictions2 = fcst.predict(horizon)
    pd.testing.assert_frame_equal(predictions, predictions2)


# test intervals multioutput
def test_intervals_multioutput(setup_forecast_data, fcst):
    _, train, _ = setup_forecast_data
    max_horizon = 24
    _ = fcst.fit(
        train,
        horizons=max_horizon,
        prediction_intervals=PredictionIntervals(h=max_horizon),
    )
    individual_preds = fcst.predict(max_horizon)
    individual_preds_intervals = fcst.predict(max_horizon, level=[90, 80])
    # test monotonicity of intervals
    monotonic_intervals = individual_preds_intervals.filter(regex="lo|hi").apply(
        lambda x: x.is_monotonic_increasing, axis=1
    )
    assert monotonic_intervals.sum() == len(individual_preds_intervals)
    # test we can recover point forecasts with intervals
    pd.testing.assert_frame_equal(
        individual_preds, individual_preds_intervals[individual_preds.columns]
    )


# check for bad horizons & models_ states before predict
def test_bad_max_horizon(setup_forecast_data):
    df, *_ = setup_forecast_data
    fcst = MLForecast(
        models=[LinearRegression()],
        freq=1,
        lags=[12],
    )
    fcst.fit(df, horizons=2)
    fcst.preprocess(df, horizons=None)
    with pytest.raises(ValueError) as exec:
        fcst.predict(1)
    assert "Found one model per horizon" in str(exec.value)

    fcst.fit(df, horizons=None)
    fcst.preprocess(df, horizons=2)
    with pytest.raises(ValueError) as exec:
        fcst.predict(1)
    assert "Found a single model for all horizons" in str(exec.value)


# test fitted
def test_fitted_max_horizon(setup_forecast_data):
    df, train, valid = setup_forecast_data
    fcst2 = MLForecast(
        models=lgb.LGBMRegressor(n_estimators=5, random_state=0, verbosity=-1),
        freq=1,
        lags=[24],
        num_threads=1,
    )
    _ = fcst2.cross_validation(
        train,
        n_windows=2,
        h=2,
        fitted=True,
        refit=False,
    )
    fitted_cv_results = fcst2.cross_validation_fitted_values()
    train_with_cv_fitted_values = train.merge(
        fitted_cv_results, on=["unique_id", "ds"], suffixes=("_expected", "")
    )
    np.testing.assert_allclose(
        train_with_cv_fitted_values["y_expected"].values,
        train_with_cv_fitted_values["y"].values,
    )

    # test with direct models
    _ = fcst2.cross_validation(
        train,
        n_windows=2,
        h=2,
        fitted=True,
        refit=False,
        horizons=2,
    )
    max_horizon_fitted_cv_results = fcst2.cross_validation_fitted_values()
    pd.testing.assert_frame_equal(
        fitted_cv_results[lambda df: df["fold"].eq(0)],
        (
            max_horizon_fitted_cv_results[lambda df: df["fold"].eq(0) & df["h"].eq(1)]
            .drop(columns="h")
            .reset_index(drop=True)
        ),
    )


def test_refit(setup_forecast_data):
    _, train, _ = setup_forecast_data
    fcst = MLForecast(
        models=LinearRegression(),
        freq=1,
        lags=[1, 24],
    )
    horizon = 48

    for refit, expected_models in zip([True, False, 2], [4, 1, 2]):
        fcst.cross_validation(
            train,
            n_windows=4,
            h=horizon,
            refit=refit,
        )
        assert len(fcst.cv_models_) == expected_models


def test_cv_no_refit(setup_forecast_data):
    _, train, _ = setup_forecast_data

    fcst = MLForecast(
        models=lgb.LGBMRegressor(random_state=0, verbosity=-1),
        freq=1,
        lags=[24 * (i + 1) for i in range(7)],
        lag_transforms={
            1: [RollingMean(window_size=24)],
            24: [RollingMean(window_size=24)],
            48: [ExponentiallyWeightedMean(alpha=0.3)],
        },
        num_threads=1,
        target_transforms=[Differences([24])],
    )
    horizon = 48

    cv_results_no_refit = fcst.cross_validation(
        train, n_windows=2, h=horizon, step_size=horizon, refit=False
    )

    cv_results = fcst.cross_validation(
        train,
        n_windows=2,
        h=horizon,
        step_size=horizon,
        fitted=True,
    )
    pd.testing.assert_frame_equal(
        cv_results_no_refit.drop(columns="LGBMRegressor"),
        cv_results.drop(columns="LGBMRegressor"),
    )
    # test the first window has the same forecasts
    first_cutoff = cv_results["cutoff"].iloc[0]  # noqa
    pd.testing.assert_frame_equal(
        cv_results_no_refit.query("cutoff == @first_cutoff"),
        cv_results.query("cutoff == @first_cutoff"),
    )

    # test next windows have different forecasts
    no_refit_other_windows = cv_results_no_refit.query("cutoff != @first_cutoff")
    refit_other_windows = cv_results.query("cutoff != @first_cutoff")
    # The forecasts should be different for the second window when refit=True vs refit=False
    assert not no_refit_other_windows["LGBMRegressor"].equals(
        refit_other_windows["LGBMRegressor"]
    )


@pytest.mark.parametrize("refit", [True, False])
def test_cv_weight_col(refit):
    """Test that cross_validation works with weight_col and weights are used.

    When refit=False, this is a regression test for issue #497 where the
    second CV window would fail because weight_col was not passed to new_ts._fit().
    Also verifies that weights actually affect predictions.
    """
    from sklearn.linear_model import Ridge

    series = generate_daily_series(2, min_length=100, max_length=100)

    fcst = MLForecast(
        models={"lr": Ridge()},
        freq="D",
        lags=[1],
        date_features=["dayofweek"],
    )

    # Run with uniform weights
    series["weight"] = 1.0
    result_uniform = fcst.cross_validation(
        series,
        weight_col="weight",
        static_features=[],
        n_windows=2,
        h=7,
        refit=refit,
    )

    # Run with skewed weights (higher weight on recent samples)
    series["weight"] = np.arange(len(series), dtype=float)
    result_skewed = fcst.cross_validation(
        series,
        weight_col="weight",
        static_features=[],
        n_windows=2,
        h=7,
        refit=refit,
    )

    assert result_uniform.shape[0] == 2 * 2 * 7  # 2 series * 2 windows * 7 horizon
    assert result_skewed.shape[0] == 2 * 2 * 7
    # Predictions should differ when weights change, proving weights are used
    assert not np.allclose(result_uniform["lr"].values, result_skewed["lr"].values)


@pytest.mark.parametrize("max_horizon", [None, 2])
def test_cv_refit_false_with_grouped_expanding_mean(
    max_horizon, grouped_expanding_mean_df
):
    fcst = MLForecast(
        models=[LinearRegression()],
        freq="D",
        lags=[1],
        lag_transforms={1: [ExpandingMean(bucket_by=["cat_code"])]},
    )

    cv = fcst.cross_validation(
        grouped_expanding_mean_df,
        n_windows=2,
        h=2,
        static_features=["cat_code"],
        refit=False,
        horizons=max_horizon,
    )

    assert not cv.empty
    assert "LinearRegression" in cv.columns
    assert cv["LinearRegression"].notna().all()


def test_cv_input_size(setup_forecast_data, fcst):
    _, train, _ = setup_forecast_data
    horizon = 48
    # cv with input_size
    input_size = 300
    _ = fcst.cross_validation(
        train,
        n_windows=2,
        h=horizon,
        step_size=horizon,
        input_size=input_size,
        keep_last_n=input_size,
    )
    series_lengths = np.diff(fcst.ts.ga.indptr)
    unique_lengths = np.unique(series_lengths)
    assert unique_lengths.size == 1
    assert unique_lengths[0] == input_size


# one model per horizon
def test_model_per_horizon(setup_forecast_data, fcst):
    _, train, _ = setup_forecast_data
    horizon = 48

    cv_results2 = fcst.cross_validation(
        train,
        n_windows=2,
        h=horizon,
        step_size=horizon,
        horizons=horizon,
    )

    cv_results = fcst.cross_validation(
        train,
        n_windows=2,
        h=horizon,
        step_size=horizon,
        fitted=True,
    )

    # the first entry per id and window is the same
    pd.testing.assert_frame_equal(
        cv_results.groupby(["unique_id", "cutoff"]).head(1),
        cv_results2.groupby(["unique_id", "cutoff"]).head(1),
    )
    # the rest is different
    assert not cv_results.equals(cv_results2)


# one model per horizon with prediction intervals
def test_model_per_horizon_with_prediction_intervals(setup_forecast_data, fcst):
    _, train, _ = setup_forecast_data
    horizon = 48

    cv_results2_intervals = fcst.cross_validation(
        train,
        n_windows=2,
        h=horizon,
        step_size=horizon,
        horizons=horizon,
        prediction_intervals=PredictionIntervals(n_windows=2, h=horizon),
        level=[80, 90],
    )

    cv_results_intervals = fcst.cross_validation(
        train,
        n_windows=2,
        h=horizon,
        step_size=horizon,
        prediction_intervals=PredictionIntervals(h=horizon),
        level=[80, 90],
    )
    # the first entry per id and window is the same
    pd.testing.assert_frame_equal(
        cv_results_intervals.groupby(["unique_id", "cutoff"]).head(1),
        cv_results2_intervals.groupby(["unique_id", "cutoff"]).head(1),
    )
    # the rest is different
    assert not cv_results_intervals.equals(cv_results2_intervals)


def test_wrong_frequency_error():
    # wrong frequency raises error
    df_wrong_freq = pd.DataFrame(
        {"ds": pd.to_datetime(["2020-01-02", "2020-02-02", "2020-03-02", "2020-04-02"])}
    )
    df_wrong_freq["unique_id"] = "id1"
    df_wrong_freq["y"] = 1
    fcst_wrong_freq = MLForecast(
        models=[LinearRegression()],
        freq="MS",
        lags=[1],
    )
    with pytest.raises(ValueError, match="freq"):
        fcst_wrong_freq.cross_validation(df_wrong_freq, n_windows=1, h=1)


def test_best_iter(setup_forecast_data):
    _, train, _ = setup_forecast_data
    horizon = 48

    cv = LightGBMCV(
        freq=1,
        lags=[24 * (i + 1) for i in range(7)],
        lag_transforms={
            48: [ExponentiallyWeightedMean(alpha=0.3)],
        },
        num_threads=1,
        target_transforms=[Differences([24])],
    )
    _ = cv.fit(
        train,
        n_windows=2,
        h=horizon,
        params={"verbosity": -1},
    )

    fcst = MLForecast.from_cv(cv)
    assert cv.best_iteration_ == fcst.models["LGBMRegressor"].n_estimators


def test_preds_day():
    series = generate_daily_series(
        100, equal_ends=True, n_static_features=2, static_as_categorical=False
    )
    non_std_series = series.copy()
    non_std_series["ds"] = non_std_series.groupby("unique_id", observed=True).cumcount()
    non_std_series = non_std_series.rename(
        columns={"unique_id": "some_id", "ds": "time", "y": "value"}
    )
    models = [
        lgb.LGBMRegressor(n_jobs=1, random_state=0, verbosity=-1),
        xgb.XGBRegressor(n_jobs=1, random_state=0),
    ]
    flow_params = dict(
        models=models,
        lags=[7],
        lag_transforms={1: [ExpandingMean()], 7: [RollingMean(window_size=14)]},
        num_threads=2,
    )
    fcst = MLForecast(freq=1, **flow_params)
    non_std_preds = fcst.fit(
        non_std_series,
        id_col="some_id",
        time_col="time",
        target_col="value",
        static_features=["static_0", "static_1"],
    ).predict(7)
    non_std_preds = non_std_preds.rename(columns={"some_id": "unique_id"})
    fcst = MLForecast(freq="D", **flow_params)
    preds = fcst.fit(series, static_features=["static_0", "static_1"]).predict(7)
    pd.testing.assert_frame_equal(
        preds.drop(columns="ds"), non_std_preds.drop(columns="time")
    )


@pytest.fixture
def non_std_series():
    series = generate_daily_series(
        100, equal_ends=True, n_static_features=2, static_as_categorical=False
    )
    non_std_series = series.copy()
    non_std_series["ds"] = non_std_series.groupby("unique_id", observed=True).cumcount()
    non_std_series = non_std_series.rename(
        columns={"unique_id": "some_id", "ds": "time", "y": "value"}
    )
    return non_std_series


def assert_cross_validation(data, add_exogenous=False):
    n_windows = 2
    h = 14
    fcst = MLForecast(lgb.LGBMRegressor(verbosity=-1), freq=1, lags=[7, 14])
    if add_exogenous:
        data = data.assign(ex1=lambda x: np.arange(0, len(x)))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        backtest_results = fcst.cross_validation(
            df=data,
            n_windows=n_windows,
            h=h,
            id_col="some_id",
            time_col="time",
            target_col="value",
            static_features=["some_id", "static_0", "static_1"],
        )
    renamer = {"some_id": "unique_id", "time": "ds", "value": "y"}
    backtest_results = backtest_results.rename(columns=renamer)
    renamed = data.rename(columns=renamer)
    manual_results = []
    for cutoff, train, valid in ufp.backtest_splits(
        renamed, n_windows, h, "unique_id", "ds", 1
    ):
        fcst.fit(train, static_features=["unique_id", "static_0", "static_1"])
        if add_exogenous:
            X_df = valid.drop(columns=["y", "static_0", "static_1"]).reset_index()
        else:
            X_df = None
        pred = fcst.predict(h, X_df=X_df)
        res = valid[["unique_id", "ds", "y"]].copy()
        res = res.merge(cutoff, on="unique_id")
        res = res[["unique_id", "ds", "cutoff", "y"]].copy()
        manual_results.append(res.merge(pred, on=["unique_id", "ds"], how="left"))
    manual_results = pd.concat(manual_results)
    pd.testing.assert_frame_equal(
        backtest_results, manual_results.reset_index(drop=True)
    )


def test_cross_validation(non_std_series):
    assert_cross_validation(non_std_series)
    assert_cross_validation(non_std_series, add_exogenous=True)


# test short series in cv
def test_short_series_in_cv():
    series = generate_daily_series(
        n_series=100,
        min_length=20,
        max_length=51,
        equal_ends=True,
    )
    horizon = 10
    n_windows = 4
    fcst = MLForecast(models=[LinearRegression()], freq="D", lags=[1])
    cv_res = fcst.cross_validation(series, h=horizon, n_windows=n_windows)
    series_per_cutoff = cv_res.groupby("cutoff")["unique_id"].nunique()
    series_sizes = series["unique_id"].value_counts().sort_index()
    for i in range(4):
        assert (
            series_per_cutoff.iloc[i]
            == series_sizes.gt((n_windows - i) * horizon).sum()
        )


@pytest.fixture
def polars_pandas_test_data():
    """Generate test data for polars/pandas compatibility tests."""
    horizon = 2
    series_pl = generate_daily_series(
        10,
        n_static_features=2,
        static_as_categorical=False,
        equal_ends=True,
        engine="polars",
    )
    series_pd = generate_daily_series(
        10,
        n_static_features=2,
        static_as_categorical=False,
        equal_ends=True,
        engine="pandas",
    )
    series_pd = series_pd.rename(columns={"static_0": "product_id"})
    prices_pd = generate_prices_for_series(series_pd, horizon)
    prices_pd["weight"] = np.random.rand(prices_pd.shape[0])
    prices_pd["unique_id"] = prices_pd["unique_id"].astype(series_pd["unique_id"].dtype)
    series_pd = series_pd.merge(prices_pd, on=["unique_id", "ds"])

    prices_pl = pl.from_pandas(prices_pd)
    uids_series, uids_prices = match_if_categorical(
        series_pl["unique_id"], prices_pl["unique_id"]
    )
    series_pl = series_pl.with_columns(uids_series)
    prices_pl = prices_pl.with_columns(uids_prices)
    series_pl = series_pl.rename({"static_0": "product_id"}).join(
        prices_pl, on=["unique_id", "ds"]
    )
    permutation = np.random.choice(
        series_pl.shape[0], series_pl.shape[0], replace=False
    )
    series_pl = series_pl[permutation]
    series_pd = series_pd.iloc[permutation]

    base_cfg = dict(
        models=[LinearRegression(), lgb.LGBMRegressor(verbosity=-1)],
        lags=[1, 2],
        lag_transforms={
            1: [ExpandingMean()],
            2: [ExpandingMean()],
        },
        date_features=["day", "month", "week", "year"],
        target_transforms=[Differences([1, 2]), LocalStandardScaler()],
    )
    cfg_pl = dict(**base_cfg, freq="1d")
    cfg_pd = dict(**base_cfg, freq="D")
    fit_kwargs = dict(
        fitted=True,
        prediction_intervals=PredictionIntervals(h=horizon),
        static_features=["product_id", "static_1"],
        weight_col="weight",
    )
    predict_kwargs = dict(
        h=2,
        level=[80, 95],
    )
    cv_kwargs = dict(
        n_windows=2,
        h=horizon,
        fitted=True,
        static_features=["product_id", "static_1"],
        weight_col="weight",
    )

    return {
        "series_pl": series_pl,
        "series_pd": series_pd,
        "prices_pl": prices_pl,
        "prices_pd": prices_pd,
        "cfg_pl": cfg_pl,
        "cfg_pd": cfg_pd,
        "fit_kwargs": fit_kwargs,
        "predict_kwargs": predict_kwargs,
        "cv_kwargs": cv_kwargs,
        "horizon": horizon,
    }


@pytest.mark.parametrize("max_horizon,as_numpy", product([None, 2], [True, False]))
def test_polars_pandas_compatibility(polars_pandas_test_data, max_horizon, as_numpy):
    """Test that polars and pandas produce identical results."""
    data = polars_pandas_test_data

    # Skip as_numpy=False for now due to LightGBM/Polars compatibility issues
    if not as_numpy:
        pytest.skip("LightGBM with polars DataFrames not fully supported yet")

    fcst_pl = MLForecast(**data["cfg_pl"])
    fcst_pl.fit(
        data["series_pl"],
        horizons=max_horizon,
        as_numpy=as_numpy,
        **data["fit_kwargs"],
    )
    fitted_pl = fcst_pl.forecast_fitted_values()
    if max_horizon is not None:
        fitted_pl = pl.concat(
            [
                fcst_pl.forecast_fitted_values(h=hidx)
                for hidx in range(1, max_horizon + 1)
            ]
        )
    preds_pl = fcst_pl.predict(X_df=data["prices_pl"], **data["predict_kwargs"])
    preds_pl_subset = fcst_pl.predict(
        X_df=data["prices_pl"], ids=fcst_pl.ts.uids[[0, 6]], **data["predict_kwargs"]
    )
    cv_pl = fcst_pl.cross_validation(
        data["series_pl"], as_numpy=as_numpy, **data["cv_kwargs"]
    )
    cv_fitted_pl = fcst_pl.cross_validation_fitted_values()

    fcst_pd = MLForecast(**data["cfg_pd"])
    fcst_pd.fit(
        data["series_pd"],
        horizons=max_horizon,
        as_numpy=as_numpy,
        **data["fit_kwargs"],
    )
    fitted_pd = fcst_pd.forecast_fitted_values()
    if max_horizon is not None:
        fitted_pd = pd.concat(
            [
                fcst_pd.forecast_fitted_values(h=hidx)
                for hidx in range(1, max_horizon + 1)
            ],
            ignore_index=True,
        )
    preds_pd = fcst_pd.predict(X_df=data["prices_pd"], **data["predict_kwargs"])
    preds_pd_subset = fcst_pd.predict(
        X_df=data["prices_pd"], ids=fcst_pd.ts.uids[[0, 6]], **data["predict_kwargs"]
    )
    assert preds_pd_subset["unique_id"].unique().tolist() == ["id_0", "id_6"]
    cv_pd = fcst_pd.cross_validation(
        data["series_pd"], as_numpy=as_numpy, **data["cv_kwargs"]
    )
    cv_fitted_pd = fcst_pd.cross_validation_fitted_values()

    if max_horizon is not None:
        fitted_pl = fitted_pl.with_columns(pl.col("h").cast(pl.Int64))
        for h in range(max_horizon):
            fitted_h = fitted_pl.filter(pl.col("h").eq(h + 1))
            series_offset = (
                data["series_pl"]
                .sort("unique_id", "ds")
                .with_columns(pl.col("y").shift(-h).over("unique_id"))
            )
            series_filtered = (
                fitted_h[["unique_id", "ds"]]
                .join(series_offset, on=["unique_id", "ds"])
                .sort(["unique_id", "ds"])
            )
            np.testing.assert_allclose(series_filtered["y"], fitted_h["y"])
    else:
        series_filtered = (
            fitted_pl[["unique_id", "ds"]]
            .join(data["series_pl"], on=["unique_id", "ds"])
            .sort(["unique_id", "ds"])
        )
        np.testing.assert_allclose(series_filtered["y"], fitted_pl["y"])

    pd.testing.assert_frame_equal(fitted_pl.to_pandas(), fitted_pd)
    pd.testing.assert_frame_equal(preds_pl.to_pandas(), preds_pd)
    pd.testing.assert_frame_equal(preds_pl_subset.to_pandas(), preds_pd_subset)
    pd.testing.assert_frame_equal(cv_pl.to_pandas(), cv_pd)
    pd.testing.assert_frame_equal(
        cv_fitted_pl.with_columns(pl.col("fold").cast(pl.Int64)).to_pandas(),
        cv_fitted_pd,
    )


# test transforms are inverted correctly when series were dropped
def test_transforms_inverted_when_series_dropped():
    """Test that transforms are inverted correctly when series were dropped."""
    series = generate_daily_series(10, min_length=5, max_length=20)
    fcst = MLForecast(
        models=LinearRegression(),
        freq="D",
        lags=[10],
        target_transforms=[Differences([1]), LocalStandardScaler()],
    )
    fcst.fit(series, fitted=True)
    assert fcst.ts._dropped_series.size > 0
    fitted_vals = fcst.forecast_fitted_values()
    full = fitted_vals.merge(
        series, on=["unique_id", "ds"], suffixes=("_fitted", "_orig")
    )
    np.testing.assert_allclose(
        full["y_fitted"].values,
        full["y_orig"].values,
    )


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("tfm", [LocalStandardScaler(), Differences([1])])
@pytest.mark.parametrize("cv", [False, True])
def test_transforms_inverted_when_series_missing_in_horizon(engine, tfm, cv):
    """A series can be too short to have fitted values for the later horizons."""
    window = 4 if cv else 0
    df = pd.concat(
        [
            pd.DataFrame({"unique_id": uid, "ds": range(n), "y": np.arange(n) % 7.0})
            for uid, n in [("a", 4 + window), ("b", 40), ("c", 41)]
        ],
        ignore_index=True,
    )
    train = pl.from_pandas(df) if engine == "polars" else df
    fcst = MLForecast(LinearRegression(), freq=1, lags=[1], target_transforms=[tfm])
    if cv:
        fcst.cross_validation(train, n_windows=1, h=4, max_horizon=4, fitted=True)
        fitted = fcst.cross_validation_fitted_values()
    else:
        fcst.fit(train, max_horizon=4, fitted=True)
        fitted = ufp.vertical_concat(
            [fcst.forecast_fitted_values(h=h) for h in range(1, 5)]
        )
    if engine == "polars":
        fitted = fitted.to_pandas()
    assert set(fitted.loc[fitted["h"] == 1, "unique_id"]) == {"a", "b", "c"}
    assert set(fitted.loc[fitted["h"] == 4, "unique_id"]) == {"b", "c"}
    # the times are those of the first step
    fitted["ds"] += fitted["h"] - 1
    full = fitted.merge(df, on=["unique_id", "ds"], suffixes=("_fitted", "_orig"))
    assert len(full) == len(fitted)
    np.testing.assert_allclose(full["y_fitted"], full["y_orig"], atol=1e-10)


def test_auto_differences_inverted_when_series_missing_in_horizon():
    """The series left in the later horizons can need fewer differences."""
    noise = np.random.default_rng(0).random(40)
    trend = np.arange(40.0)
    series = {"a": 3 * trend[:8] ** 2, "b": 2 * trend + noise, "c": 3 * trend + noise}
    df = pd.concat(
        [
            pd.DataFrame({"unique_id": uid, "ds": range(y.size), "y": y})
            for uid, y in series.items()
        ],
        ignore_index=True,
    )
    fcst = MLForecast(
        LinearRegression(), freq=1, lags=[1], target_transforms=[AutoDifferences(2)]
    )
    fcst.fit(df, max_horizon=7, fitted=True)
    np.testing.assert_array_equal(
        fcst.ts.target_transforms[0].scaler_.diffs_, [2, 1, 1]
    )
    fitted = pd.concat([fcst.forecast_fitted_values(h=h) for h in range(1, 8)])
    assert set(fitted.loc[fitted["h"] == 7, "unique_id"]) == {"b", "c"}
    # the times are those of the first step
    fitted["ds"] += fitted["h"] - 1
    full = fitted.merge(df, on=["unique_id", "ds"], suffixes=("_fitted", "_orig"))
    assert len(full) == len(fitted)
    np.testing.assert_allclose(full["y_fitted"], full["y_orig"], atol=1e-10)


# save & load
def test_save_load():
    """Test saving and loading MLForecast objects."""
    series = generate_daily_series(10)
    fcst = MLForecast(
        models=LinearRegression(),
        freq="D",
        lags=[10],
        target_transforms=[Differences([1]), LocalStandardScaler()],
    )
    fcst.fit(series)
    preds = fcst.predict(10)
    with tempfile.TemporaryDirectory() as tmpdir:
        savedir = Path(tmpdir) / "fcst"
        savedir.mkdir()
        fcst.save(savedir)
        fcst2 = MLForecast.load(savedir)
    preds2 = fcst2.predict(10)
    pd.testing.assert_frame_equal(preds, preds2)


def test_direct_approach_partial_x_df_raises():
    series = generate_daily_series(5)
    h = 5
    freq = "D"
    train, future = time_features(series, freq=freq, features=["day"], h=h)
    fcst = MLForecast(models=[LinearRegression()], freq=freq)
    fcst.fit(train, horizons=h, static_features=[])
    preds = fcst.predict(h=h, X_df=future)
    assert preds.shape[0] == len(series["unique_id"].unique()) * h
    X_df_one = future.groupby("unique_id", observed=True).head(1)
    with pytest.raises(ValueError, match="Found missing inputs in X_df"):
        fcst.predict(h=h, X_df=X_df_one)


def test_direct_forecasting_exogenous_alignment():
    """Test that direct forecasting correctly aligns exogenous features to each horizon.

    This test reproduces the bug reported in issue #496 where direct forecasting
    only uses exogenous features from horizon 1 for all horizons. The test creates
    two versions of exogenous data:
    1. test_X_df: Correct Fourier features for all horizons
    2. test_X_df_zeros: Fourier features zeroed out for horizon > 1

    Before fix: Predictions are identical (bug - only horizon 1 features used)
    After fix: Predictions differ (correct - each horizon uses its aligned features)
    """
    H = 3
    df = generate_series(3, freq="W", min_length=104, n_static_features=1)
    df, _ = fourier(df, freq="W", season_length=52, k=1, h=H)

    # Train/test split
    test = df.groupby("unique_id").tail(H)
    train = df.drop(test.index)
    test_X_df = test.drop(columns=["static_0", "y"])

    # Create version with zeros for horizon > 1
    test_X_df_zeros = test_X_df.copy()
    test_X_df_zeros["is_first_ds"] = test_X_df_zeros.groupby("unique_id")[
        "ds"
    ].transform(lambda x: x == x.min())
    test_X_df_zeros.loc[~test_X_df_zeros["is_first_ds"], ["sin1_52", "cos1_52"]] = 0
    test_X_df_zeros = test_X_df_zeros.drop(columns="is_first_ds")

    # Fit and predict
    fcst = MLForecast(
        models=lgb.LGBMRegressor(random_state=0, verbosity=-1),
        freq="W",
        lags=[1],
        date_features=["month"],
    )
    fcst.fit(train, static_features=["static_0"], horizons=H)

    preds_correct = fcst.predict(h=H, X_df=test_X_df)
    preds_zeros = fcst.predict(h=H, X_df=test_X_df_zeros)

    # After fix: predictions should be DIFFERENT
    # (before fix they are identical, proving the bug)
    assert not np.allclose(
        preds_correct["LGBMRegressor"].values, preds_zeros["LGBMRegressor"].values
    )


def test_direct_forecasting_perfect_exogenous_fit():
    """Test that direct forecasting correctly uses exogenous features for each horizon.

    This test validates that when a model is trained with a perfect linear relationship
    between the target and an exogenous feature (y = X), the predictions at each horizon
    correctly use the aligned exogenous features from X_df. If properly implemented,
    predictions should equal the exogenous feature values.
    """
    H = 3

    # Create simple training data where y = X (perfect linear relationship)
    df = pd.DataFrame(
        {
            "ds": np.arange(7),
            "X": np.arange(7),
            "unique_id": "ex",
            "y": np.arange(7),
        }
    )

    # Create test dataframe with exogenous features for prediction
    test_df = pd.DataFrame(
        {
            "ds": np.arange(7, 10),
            "X": np.arange(7, 10),
            "unique_id": "ex",
        }
    )

    # Fit with horizons to enable direct forecasting
    fcst = MLForecast(
        models=[LinearRegression()],
        freq=1,
    )
    fcst.fit(df, static_features=[], horizons=H)

    # Predict using exogenous features
    individual_preds = fcst.predict(h=H, X_df=test_df)

    # Validation: predictions should equal the exogenous feature values
    # This proves each horizon model uses the correct aligned features
    np.testing.assert_allclose(
        individual_preds["LinearRegression"].values,
        test_df["X"].values,
        rtol=1e-10,
        err_msg="Direct forecasting predictions do not match expected exogenous feature values",
    )


def test_direct_forecasting_uses_origin_features_for_every_horizon():
    # every horizon's model is trained on the lag and date features of the
    # forecast origin, so predict must not advance them from one horizon to the next
    ds = pd.date_range("2024-01-01", periods=20, freq="D")
    df = pd.DataFrame({"unique_id": "a", "ds": ds, "y": np.arange(20.0)})
    fcst = MLForecast(
        models=[LinearRegression()],
        freq="D",
        lags=[1],
        lag_transforms={1: [ExpandingMean()]},
        date_features=["dayofweek"],
    )
    fcst.fit(df, horizons=3)
    seen = []

    def capture(X):
        seen.append(X)
        return X

    preds = fcst.predict(3, before_predict_callback=capture)
    for X in seen[1:]:
        pd.testing.assert_frame_equal(X, seen[0])
    np.testing.assert_allclose(preds["LinearRegression"], [20.0, 21.0, 22.0])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize(
    "horizons",
    [4, [1, 3, 4], [2, 4]],
)
@pytest.mark.parametrize("pooled", [False, True])
def test_direct_forecasting_features_match_training_origin_row(
    engine, horizons, pooled
):
    # training builds horizon h's row from the origin's lag, date and pooled
    # features (pooled buckets keyed on the origin's promo) and reads only the
    # dynamic exog from h steps ahead, so predict must do the same
    n_train, H = 30, 4
    rng = np.random.default_rng(0)
    ds = pd.date_range("2024-01-01", periods=n_train + H, freq="D")
    full = pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": uid,
                    "ds": ds,
                    "y": rng.normal(size=n_train + H).cumsum(),
                    "x": rng.normal(size=n_train + H),
                    "promo": np.append(np.arange(n_train) % 2, future_promo),
                }
            )
            for uid, future_promo in [("a", [0, 1, 1, 1]), ("b", [1, 0, 0, 0])]
        ],
        ignore_index=True,
    )
    origin = ds[n_train]
    lag_transforms = {1: [ExpandingMean()]}
    if pooled:
        lag_transforms[2] = [
            RollingMean(3, bucket_by=["unique_id", "promo"]),
            ExpandingMean(bucket_by=["promo"]),
        ]
    if engine == "polars":
        freq, date_features = "1d", ["weekday"]
        full = pl.from_pandas(full)
    else:
        freq, date_features = "D", ["dayofweek"]

    def make():
        return MLForecast(
            models=[LinearRegression()],
            freq=freq,
            lags=[1, 2],
            lag_transforms=lag_transforms,
            date_features=date_features,
        )

    is_future = full["ds"] >= origin
    train = ufp.filter_with_mask(full, ~is_future)
    X_df = ufp.drop_columns(ufp.filter_with_mask(full, is_future), ["y"])
    fcst = make()
    fcst.fit(train, static_features=[], horizons=horizons)
    seen = []
    fcst.predict(H, X_df=X_df, before_predict_callback=lambda X: seen.append(X) or X)

    prep = make().preprocess(full, static_features=[], dropna=False, horizons=horizons)
    if engine == "polars":
        prep, X_df = prep.to_pandas(), X_df.to_pandas()
    origin_rows = prep[prep["ds"] == origin].reset_index(drop=True)
    steps = [h - 1 for h in sorted(fcst.models_["LinearRegression"])]
    assert len(seen) == len(steps)
    for h, X in zip(steps, seen):
        if engine == "polars":
            X = X.to_pandas()
        expected = origin_rows[X.columns].copy()
        step_rows = X_df[X_df["ds"] == ds[n_train + h]].reset_index(drop=True)
        # promo is only a model feature when no lag transform is keyed on it
        exog = [c for c in ["x", "promo"] if c in X.columns]
        expected[exog] = step_rows[exog]
        pd.testing.assert_frame_equal(
            X.reset_index(drop=True), expected, check_dtype=False
        )


@pytest.mark.parametrize("as_numpy", [False, True])
def test_direct_forecasting_in_place_callback_does_not_leak(as_numpy):
    # without X_df every horizon reuses the origin features (shared when every
    # static is a feature), so a callback editing its input in place must not
    # leak into later horizons or models
    df = generate_daily_series(2, n_static_features=1)
    fcst = MLForecast(
        models={"a": LinearRegression(), "b": LinearRegression()},
        freq="D",
        lags=[1, 2],
        lag_transforms={1: [ExpandingMean()]},
    )
    fcst.fit(df, static_features=["static_0"], horizons=3, as_numpy=as_numpy)
    clean = []
    fcst.predict(3, before_predict_callback=lambda X: clean.append(np.array(X)) or X)

    def bump(X):
        if as_numpy:
            X[:, -1] += 1
        else:
            X.iloc[:, -1] += 1
        return X

    seen = []
    fcst.predict(
        3, before_predict_callback=lambda X: seen.append(np.array(bump(X))) or X
    )
    assert len(seen) == len(clean) == 6
    for X_clean, X_seen in zip(clean, seen):
        X_clean[:, -1] += 1
        np.testing.assert_allclose(X_seen, X_clean)


def test_date_feature_dummies_raw_source_column_not_required_as_exog():
    """Raw source column (e.g. 'dayofweek') is excluded from required exog when dummies are used."""
    df = generate_daily_series(2, n_static_features=0)
    df["dayofweek"] = df["ds"].dt.dayofweek
    fcst = MLForecast(
        models=[LinearRegression()],
        freq="D",
        lags=[1],
        date_features=["dayofweek"],
        date_features_as_dummies=True,
    )
    fcst.fit(df, static_features=[])
    assert fcst.ts._dynamic_exog_cols == []
    assert "dayofweek" not in fcst.ts.features_order_
    preds = fcst.predict(h=2)
    assert preds["LinearRegression"].notna().all()


@pytest.mark.parametrize(
    "horizons",
    [
        [1, 3],
        [1, 3, 5, 7],
        [1, 7],
        [2, 4, 6],
        [1, 2, 3],  # contiguous horizons
    ],
)
def test_direct_forecasting_perfect_exogenous_fit_with_horizons(horizons):
    """Test that sparse horizons correctly use exogenous features for each trained horizon.

    This test validates that when using the `horizons` parameter:
    1. Predictions are only made for the specified horizons
    2. Each horizon's prediction correctly uses its aligned exogenous features
    3. The output timestamps (ds) are correct for the sparse horizons

    With y = X (perfect linear relationship), predictions should equal the
    exogenous feature values at the corresponding horizon timestamps.
    """
    max_h = max(horizons)
    last_train_ds = 10

    # Create training data where y = X (perfect linear relationship)
    df = pd.DataFrame(
        {
            "ds": np.arange(last_train_ds + 1),
            "X": np.arange(last_train_ds + 1),
            "unique_id": "ex",
            "y": np.arange(last_train_ds + 1),
        }
    )

    # Create test dataframe with exogenous features for all possible prediction timestamps
    test_df = pd.DataFrame(
        {
            "ds": np.arange(last_train_ds + 1, last_train_ds + 1 + max_h),
            "X": np.arange(last_train_ds + 1, last_train_ds + 1 + max_h),
            "unique_id": "ex",
        }
    )

    # Fit with sparse horizons
    fcst = MLForecast(
        models=[LinearRegression()],
        freq=1,
    )
    fcst.fit(df, static_features=[], horizons=horizons)

    # Verify correct number of models trained
    assert len(fcst.models_["LinearRegression"]) == len(horizons)
    # Models are keyed by 1-indexed horizon
    expected_keys = set(horizons)
    assert set(fcst.models_["LinearRegression"].keys()) == expected_keys

    # Predict using exogenous features
    preds = fcst.predict(h=max_h, X_df=test_df)

    # Verify correct number of predictions (one per horizon)
    assert preds.shape[0] == len(horizons)

    # Verify timestamps are correct
    expected_ds = [last_train_ds + h for h in horizons]
    np.testing.assert_array_equal(
        preds["ds"].values,
        expected_ds,
        err_msg=f"Timestamps mismatch for horizons={horizons}",
    )

    # Verify predictions equal the exogenous feature values at the correct timestamps
    # For y = X, prediction at ds=t should equal X[t] = t
    expected_values = np.array(expected_ds, dtype=float)
    np.testing.assert_allclose(
        preds["LinearRegression"].values,
        expected_values,
        rtol=1e-10,
        err_msg=f"Predictions do not match expected values for horizons={horizons}",
    )


def test_direct_forecasting_perfect_exogenous_fit_horizons_list_vs_int():
    """Test that horizons=[1,2,3] produces identical results to horizons=3.

    This validates that a list of contiguous horizons produces the same
    predictions as the equivalent int.
    """
    last_train_ds = 10
    H = 5

    # Create training data where y = X
    df = pd.DataFrame(
        {
            "ds": np.arange(last_train_ds + 1),
            "X": np.arange(last_train_ds + 1),
            "unique_id": "ex",
            "y": np.arange(last_train_ds + 1),
        }
    )

    # Create test dataframe
    test_df = pd.DataFrame(
        {
            "ds": np.arange(last_train_ds + 1, last_train_ds + 1 + H),
            "X": np.arange(last_train_ds + 1, last_train_ds + 1 + H),
            "unique_id": "ex",
        }
    )

    # Fit with an int horizons
    fcst_max = MLForecast(models=[LinearRegression()], freq=1)
    fcst_max.fit(df, static_features=[], horizons=H)
    preds_max = fcst_max.predict(h=H, X_df=test_df)

    # Fit with equivalent horizons
    fcst_horizons = MLForecast(models=[LinearRegression()], freq=1)
    fcst_horizons.fit(df, static_features=[], horizons=list(range(1, H + 1)))
    preds_horizons = fcst_horizons.predict(h=H, X_df=test_df)

    # Results should be identical
    pd.testing.assert_frame_equal(preds_max, preds_horizons)


def test_direct_forecasting_perfect_exogenous_fit_multiple_series():
    """Test sparse horizons with multiple time series.

    Validates that sparse horizons work correctly when forecasting multiple series,
    with correct timestamps and predictions for each series.
    """
    horizons = [1, 3, 5]
    max_h = max(horizons)
    n_series = 5

    # Generate series structure using generate_daily_series
    df = generate_daily_series(n_series, min_length=20, max_length=20, equal_ends=True)

    # Add exogenous feature X and set y = X for perfect linear relationship
    # Use cumcount within each series to create unique X values
    df = df.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    df["X"] = df.groupby("unique_id", observed=True).cumcount().astype(float)
    df["y"] = df["X"]

    # Fit with sparse horizons
    fcst = MLForecast(models=[LinearRegression()], freq="D")
    fcst.fit(df, static_features=[], horizons=horizons)

    # Create future dataframe using make_future_dataframe
    future_df = fcst.make_future_dataframe(h=max_h)

    # Add exogenous feature X to future dataframe
    # X continues from where training left off (20, 21, 22, ...)
    future_df = future_df.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    future_df["X"] = future_df.groupby("unique_id", observed=True).cumcount() + 20.0

    preds = fcst.predict(h=max_h, X_df=future_df)

    # Should have len(horizons) predictions per series
    assert preds.shape[0] == n_series * len(horizons)

    # Get last dates from training data
    last_dates = df.groupby("unique_id", observed=True)["ds"].max()

    # Verify each series has correct predictions
    for uid in df["unique_id"].unique():
        series_preds = preds[preds["unique_id"] == uid].sort_values("ds")
        assert series_preds.shape[0] == len(horizons)

        # Verify timestamps are correct for sparse horizons
        expected_dates = [last_dates[uid] + pd.Timedelta(days=h) for h in horizons]
        assert series_preds["ds"].tolist() == expected_dates

        # Verify predictions match expected X values (y = X)
        # X values at horizons [1, 3, 5] are [20, 22, 24] (0-indexed from end of training)
        expected_values = np.array([20 + h - 1 for h in horizons], dtype=float)
        np.testing.assert_allclose(
            series_preds["LinearRegression"].values, expected_values, rtol=1e-10
        )


# Tests for horizons parameter
def test_horizons_basic():
    """Test that horizons=[7, 14] creates exactly 2 models."""
    df = generate_daily_series(10, min_length=50, max_length=100)
    fcst = MLForecast(
        models=[LinearRegression()],
        freq="D",
        lags=[1, 7],
    )
    fcst.fit(df, horizons=[7, 14])

    # Verify only 2 models trained per model name
    assert len(fcst.models_["LinearRegression"]) == 2
    # Models are stored as dict keyed by 1-indexed horizon
    assert set(fcst.models_["LinearRegression"].keys()) == {7, 14}

    fcst.fit(df, horizons=np.int64(2))
    assert set(fcst.models_["LinearRegression"].keys()) == {1, 2}

    for horizons in [7.0, iter([1, 3])]:
        with pytest.raises(ValueError, match="positive integer or a list"):
            fcst.fit(df, horizons=horizons)

    fcst.fit(df, horizons=np.array([1, 3]))
    assert set(fcst.models_["LinearRegression"].keys()) == {1, 3}

    fcst.fit(df, horizons={4, 2})
    assert set(fcst.models_["LinearRegression"].keys()) == {2, 4}


def test_horizons_validation_empty():
    """Test error for empty horizons list."""
    df = generate_daily_series(10, min_length=50, max_length=100)
    fcst = MLForecast(
        models=[LinearRegression()],
        freq="D",
        lags=[1, 7],
    )
    with pytest.raises(ValueError, match="cannot be empty"):
        fcst.fit(df, horizons=[])


def test_horizons_validation_non_positive():
    """Test error for non-positive horizons."""
    df = generate_daily_series(10, min_length=50, max_length=100)
    fcst = MLForecast(
        models=[LinearRegression()],
        freq="D",
        lags=[1, 7],
    )
    with pytest.raises(ValueError, match="positive integers"):
        fcst.fit(df, horizons=[0, 7, 14])

    with pytest.raises(ValueError, match="positive integers"):
        fcst.fit(df, horizons=[-1, 7])

    for horizons in [0, -1]:
        with pytest.raises(ValueError, match="positive integer"):
            fcst.fit(df, horizons=horizons)


def test_horizon_features_invalid_type():
    df = generate_daily_series(2, min_length=30, max_length=30)
    fcst = MLForecast(models=[LinearRegression()], freq="D", lags=[1])
    with pytest.raises(ValueError, match="dictionary .* or a list of templates"):
        fcst.fit(df, horizons=2, horizon_features="bookings_horizon_{h}")


def test_options_are_keyword_only():
    df = generate_daily_series(2, min_length=30, max_length=30)
    fcst = MLForecast(models=[LinearRegression()], freq="D", lags=[1])
    calls = [
        lambda: fcst.fit(df, "unique_id"),
        lambda: fcst.preprocess(df, "unique_id"),
        lambda: fcst.history_warmup(df, "unique_id"),
        lambda: fcst.cross_validation(df, 2, 1, "unique_id"),
    ]
    for call in calls:
        with pytest.raises(TypeError, match="positional argument"):
            call()


def test_horizons_validation_non_integer():
    """Test error for non-integer horizons."""
    df = generate_daily_series(10, min_length=50, max_length=100)
    fcst = MLForecast(
        models=[LinearRegression()],
        freq="D",
        lags=[1, 7],
    )
    with pytest.raises(ValueError, match="positive integers"):
        fcst.fit(df, horizons=[7.5, 14])


def test_horizons_duplicate_handling():
    """Test that horizons=[7, 7, 14] deduplicates to [7, 14]."""
    df = generate_daily_series(10, min_length=50, max_length=100)
    fcst = MLForecast(
        models=[LinearRegression()],
        freq="D",
        lags=[1, 7],
    )
    fcst.fit(df, horizons=[7, 7, 14, 14])

    # Should have exactly 2 models after deduplication
    assert len(fcst.models_["LinearRegression"]) == 2
    assert set(fcst.models_["LinearRegression"].keys()) == {7, 14}


def test_horizons_prediction():
    """Test that predict(h=14) with horizons=[7, 14] works correctly."""
    df = generate_daily_series(10, min_length=50, max_length=100)
    fcst = MLForecast(
        models=[LinearRegression()],
        freq="D",
        lags=[1, 7],
    )
    fcst.fit(df, horizons=[7, 14])

    # Predict for horizon 14
    preds = fcst.predict(h=14)

    # Should only have predictions for the trained horizons (7 and 14)
    # Each series gets 2 predictions
    n_series = df["unique_id"].nunique()
    assert preds.shape[0] == n_series * 2

    # Check that dates are correct (at h=7 and h=14 from last date)
    last_dates = df.groupby("unique_id", observed=True)["ds"].max()
    for uid in df["unique_id"].unique():
        uid_preds = preds[preds["unique_id"] == uid]
        expected_dates = [
            last_dates[uid] + pd.Timedelta(days=7),
            last_dates[uid] + pd.Timedelta(days=14),
        ]
        assert uid_preds["ds"].tolist() == expected_dates


def test_horizons_prediction_partial():
    """Test that predict(h=10) with horizons=[7, 14] only returns h=7."""
    df = generate_daily_series(10, min_length=50, max_length=100)
    fcst = MLForecast(
        models=[LinearRegression()],
        freq="D",
        lags=[1, 7],
    )
    fcst.fit(df, horizons=[7, 14])

    # Predict for horizon 10 (only h=7 is available)
    preds = fcst.predict(h=10)

    # Should only have predictions for h=7
    n_series = df["unique_id"].nunique()
    assert preds.shape[0] == n_series * 1


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_cross_validation_sparse_horizons_missing_period(engine):
    df = generate_daily_series(2, min_length=40, max_length=40, engine=engine)
    # step 2 of the first series' window
    df = ufp.filter_with_mask(df, np.arange(80) != 37)
    fcst = MLForecast(
        models=[LinearRegression()], freq="D" if engine == "pandas" else "1d", lags=[1]
    )
    cv = partial(fcst.cross_validation, df, n_windows=1, h=4, validate_data=False)
    with pytest.raises(ValueError, match="less results than expected"):
        cv(horizons=[2, 4])
    # the missing step isn't predicted
    assert cv(horizons=[1, 4]).shape[0] == 4


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_direct_dates_match_future_dataframe_at_month_end(engine):
    ends = ["2020-01-30", "2020-01-31"]
    df = pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], 12),
            "ds": [ds for end in ends for ds in pd.date_range(end=end, periods=12)],
            "y": np.arange(24.0),
        }
    )
    freq = pd.DateOffset(months=1)
    if engine == "polars":
        df, freq = pl.from_pandas(df), "1mo"
    fcst = MLForecast(models=[LinearRegression()], freq=freq, lags=[1])
    fcst.fit(df, horizons=[2, 3], validate_data=False)
    future = fcst.make_future_dataframe(3)["ds"].to_list()
    assert fcst.predict(3)["ds"].to_list() == future[1:3] + future[4:]


@pytest.mark.parametrize("horizons", [None, 2])
def test_failed_refit_drops_previous_models(horizons):
    df = generate_daily_series(2, min_length=20, max_length=20)
    fcst = MLForecast(models=[LinearRegression()], freq="D", lags=[1])
    fcst.fit(df, horizons=horizons)
    kwargs = {"LinearRegression": {"unknown": 1}}
    with pytest.raises(TypeError, match="unknown"):
        fcst.fit(df, horizons=horizons, models_fit_kwargs=kwargs)
    assert not fcst.models_.get("LinearRegression")


def test_direct_models_keep_exog_dtypes():
    df = generate_daily_series(2, min_length=20, max_length=20)
    df["cat"] = pd.Categorical(np.resize(["a", "b", "c"], df.shape[0]))
    df["int"] = pd.array(np.arange(df.shape[0]), dtype="Int64")
    seen = []

    class Recorder(lgb.LGBMRegressor):
        def fit(self, X, y):
            seen.append(X[["cat", "int"]])
            return super().fit(X, y)

    fcst = MLForecast(
        models=[Recorder(n_estimators=1, verbosity=-1)], freq="D", lags=[1]
    )
    fcst.fit(df, horizons=2, static_features=[])
    for h, X in enumerate(seen, start=1):
        # lag1 drops the first row and the features are read h - 1 steps later
        expected = df.groupby("unique_id", observed=True).tail(-h)[["cat", "int"]]
        pd.testing.assert_frame_equal(
            X.reset_index(drop=True), expected.reset_index(drop=True)
        )


def test_horizon_target_names_cant_overwrite_columns():
    df = generate_daily_series(2, min_length=20, max_length=20)
    df["y1"] = 1.0
    fcst = MLForecast(models=[LinearRegression()], freq="D", lags=[1])
    with pytest.raises(ValueError, match=r"\['y1'\] have the same names"):
        fcst.fit(df, horizons=2, static_features=[])
    fcst.fit(df, horizons=[2], static_features=[])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_horizons_prediction_dates_series_major(engine):
    """Sparse-horizon dates stay with their series when series end on different dates (#814)."""
    data = {
        "unique_id": np.repeat(["a", "b"], 30),
        "ds": np.concatenate([np.arange(30), np.arange(10, 40)]),
        "y": np.concatenate([np.arange(30), np.arange(10, 40)]).astype(float),
    }
    df = pl.DataFrame(data) if engine == "polars" else pd.DataFrame(data)
    fcst = MLForecast(models=[LinearRegression()], freq=1, lags=[1])
    fcst.fit(df, horizons=[2, 4, 6])
    preds = fcst.predict(6)
    assert list(preds["unique_id"]) == ["a"] * 3 + ["b"] * 3
    assert list(preds["ds"]) == [31, 33, 35, 41, 43, 45]


def _tz_series(engine):
    # January: no DST transition, so local hours are a fixed shift from UTC
    times = pd.date_range("2024-01-01", periods=70, freq="h", tz="America/New_York")
    data = {
        "unique_id": np.repeat(["a", "b"], 48),
        "ds": times[:48].append(times[10:58]),
        "y": np.arange(96) % 5 + 1.0,
    }
    df = pl.DataFrame(data) if engine == "polars" else pd.DataFrame(data)
    return times, df, "1h" if engine == "polars" else "h"


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize(
    "horizons, idxs",
    [(None, [48, 49, 50, 58, 59, 60]), ([1, 3], [48, 50, 58, 60])],
    ids=["recursive", "sparse"],
)
def test_timezone_aware_prediction_dates(engine, horizons, idxs):
    times, df, freq = _tz_series(engine)
    fcst = MLForecast(models=[LinearRegression()], freq=freq, lags=[1])
    fcst.fit(df, horizons=horizons)
    ds = fcst.predict(3)["ds"]
    assert ds.dtype == df["ds"].dtype
    assert list(ds) == list(times[idxs])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_timezone_aware_hour_feature_is_local(engine):
    times, df, freq = _tz_series(engine)
    fcst = MLForecast(
        models=[LinearRegression()], freq=freq, lags=[1], date_features=["hour"]
    )
    fcst.fit(df)
    hours = []

    def record_hours(X):
        hours.extend(X["hour"])
        return X

    fcst.predict(2, before_predict_callback=record_hours)
    # one row per series per step: a, b at step 1, then a, b at step 2
    assert hours == list(times[[48, 58, 49, 59]].hour)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_timezone_aware_dates_survive_update(engine):
    times, df, freq = _tz_series(engine)
    fcst = MLForecast(models=[LinearRegression()], freq=freq, lags=[1])
    fcst.fit(df)
    fcst.update(ufp.assign_columns(fcst.make_future_dataframe(2), "y", 1.0))
    ds = fcst.predict(1)["ds"]
    assert ds.dtype == df["ds"].dtype
    assert list(ds) == list(times[[50, 60]])


def test_horizons_cross_validation():
    """Test that cross_validation works with sparse horizons parameter.

    Note: With sparse horizons, predictions are only made for trained horizons,
    so the CV result will have fewer rows than the validation set. The join
    filters to only matching timestamps.
    """
    df = generate_daily_series(10, min_length=100, max_length=150)
    fcst = MLForecast(
        models=[LinearRegression()],
        freq="D",
        lags=[1, 7],
    )

    # Use horizons=14 which is equivalent to horizons=[1,2,...,14]
    # This should work the same as before
    cv_results = fcst.cross_validation(
        df,
        n_windows=2,
        h=14,
        horizons=14,
    )

    # Should have predictions for all 14 horizons per series per window
    assert cv_results.shape[0] > 0
    assert "LinearRegression" in cv_results.columns


def test_horizons_backward_compatibility():
    """Test that horizons=5 works identically to before."""
    df = generate_daily_series(10, min_length=50, max_length=100)

    # Fit with an int horizons
    fcst1 = MLForecast(
        models=[LinearRegression()],
        freq="D",
        lags=[1, 7],
    )
    fcst1.fit(df, horizons=5)
    preds1 = fcst1.predict(h=5)

    # Models should be stored as dict with keys 1, 2, 3, 4, 5
    assert isinstance(fcst1.models_["LinearRegression"], dict)
    assert set(fcst1.models_["LinearRegression"].keys()) == {1, 2, 3, 4, 5}

    # Predictions should have 5 rows per series
    n_series = df["unique_id"].nunique()
    assert preds1.shape[0] == n_series * 5


def test_horizons_with_exogenous():
    """Test horizons with exogenous features."""
    df = generate_daily_series(5, min_length=50, max_length=60)
    df["exog"] = np.random.randn(len(df))

    fcst = MLForecast(
        models=[LinearRegression()],
        freq="D",
        lags=[1, 7],
    )
    fcst.fit(df, horizons=[7, 14], static_features=[])

    # Create future exogenous
    future_df = fcst.make_future_dataframe(h=14)
    future_df["exog"] = np.random.randn(len(future_df))

    preds = fcst.predict(h=14, X_df=future_df)
    assert preds.shape[0] > 0


@pytest.fixture(params=["pandas", "polars"])
def horizon_features_data(request):
    """Horizon-specific exogenous train/future data in pandas or polars format.

    Builds the dataframe in pandas (NaN assignment is straightforward), then
    converts to polars when needed so both formats share identical values.
    """
    H = 3
    n = 50
    df_pd = generate_daily_series(1, min_length=n, max_length=n)
    df_pd["bookings_horizon_1"] = df_pd["y"] * 0.9
    df_pd["bookings_horizon_2"] = df_pd["y"] * 0.7
    df_pd["bookings_horizon_3"] = df_pd["y"] * 0.5
    # Introduce NaNs that horizon routing must handle: h1 missing for last 2
    # rows, h2 missing for the last row.
    df_pd.iloc[-2:, df_pd.columns.get_loc("bookings_horizon_1")] = None
    df_pd.iloc[-1, df_pd.columns.get_loc("bookings_horizon_2")] = None

    exog_cols = [
        "unique_id",
        "ds",
        "bookings_horizon_1",
        "bookings_horizon_2",
        "bookings_horizon_3",
    ]
    horizon_features = {
        1: ["bookings_horizon_1"],
        2: ["bookings_horizon_2"],
        3: ["bookings_horizon_3"],
    }

    if request.param == "pandas":
        train = df_pd.iloc[:-H]
        future = df_pd.iloc[-H:][exog_cols]
        freq = "D"
    else:
        df_pl = pl.from_pandas(df_pd)  # pandas NaN → polars null automatically
        train = df_pl.head(n - H)
        future = df_pl.tail(H).select(exog_cols)
        freq = "1d"

    return {
        "train": train,
        "future": future,
        "H": H,
        "freq": freq,
        "horizon_features": horizon_features,
    }


def _to_pandas(df):
    """Normalise a pandas or polars DataFrame to pandas for assertions."""
    return df.to_pandas() if isinstance(df, pl.DataFrame) else df


def test_horizon_feature_templates_route_horizon_specific_exog(horizon_features_data):
    """Ensure direct models can route horizon-scoped exogenous features via templates."""
    data = horizon_features_data
    H, freq = data["H"], data["freq"]
    train, future = data["train"], data["future"]

    baseline = MLForecast(models=[LinearRegression()], freq=freq, lags=[1])
    baseline.fit(train, static_features=[], horizons=H)
    with pytest.raises(ValueError, match="Input X contains NaN"):
        baseline.predict(h=H, X_df=future)

    templated = MLForecast(models=[LinearRegression()], freq=freq, lags=[1])
    templated.fit(
        train,
        static_features=[],
        horizons=H,
        horizon_features=["bookings_horizon_{h}"],
    )
    assert templated.horizon_features_ == data["horizon_features"]
    preds = _to_pandas(templated.predict(h=H, X_df=future))
    assert preds.shape[0] == H
    assert preds["LinearRegression"].notna().all()


def test_horizon_features_route_horizon_specific_exog(horizon_features_data):
    """Ensure explicit horizon feature mappings are used directly and persist."""
    data = horizon_features_data
    H, freq = data["H"], data["freq"]
    train, future = data["train"], data["future"]

    fcst = MLForecast(models=[LinearRegression()], freq=freq, lags=[1])
    fcst.fit(
        train,
        static_features=[],
        horizons=H,
        horizon_features=data["horizon_features"],
    )
    assert fcst.horizon_features_ == data["horizon_features"]
    preds = _to_pandas(fcst.predict(h=H, X_df=future))
    assert preds.shape[0] == H
    np_keys = {np.int64(h): cols for h, cols in data["horizon_features"].items()}
    fcst2 = MLForecast(models=[LinearRegression()], freq=freq, lags=[1])
    fcst2.fit(train, static_features=[], horizons=H, horizon_features=np_keys)
    assert fcst2.horizon_features_ == data["horizon_features"]
    assert preds["LinearRegression"].notna().all()

    with tempfile.TemporaryDirectory() as tmpdir:
        savedir = Path(tmpdir) / "fcst"
        savedir.mkdir()
        fcst.save(savedir)
        loaded = MLForecast.load(savedir)
    assert loaded.horizon_features_ == fcst.horizon_features_
    preds_loaded = _to_pandas(loaded.predict(h=H, X_df=future))
    pd.testing.assert_frame_equal(preds, preds_loaded)


@pytest.mark.parametrize("df_engine", ["pandas", "polars"])
def test_horizon_feature_templates_require_direct_mode(df_engine):
    """Templates are only valid for direct forecasting setups."""
    df = generate_daily_series(2, min_length=30, max_length=30, engine=df_engine)
    freq = "1d" if df_engine == "polars" else "D"
    fcst = MLForecast(models=[LinearRegression()], freq=freq, lags=[1])
    with pytest.raises(ValueError, match="only supported when using `horizons`"):
        fcst.fit(df, static_features=[], horizon_features=["bookings_horizon_{h}"])


@pytest.mark.parametrize("df_engine", ["pandas", "polars"])
def test_horizon_features_require_direct_mode(df_engine):
    """Explicit horizon feature mappings are only valid for direct forecasting setups."""
    df = generate_daily_series(2, min_length=30, max_length=30, engine=df_engine)
    freq = "1d" if df_engine == "polars" else "D"
    fcst = MLForecast(models=[LinearRegression()], freq=freq, lags=[1])
    with pytest.raises(ValueError, match="only supported when using `horizons`"):
        fcst.fit(df, static_features=[], horizon_features={1: ["bookings_horizon_1"]})


@pytest.mark.parametrize("df_engine", ["pandas", "polars"])
def test_horizon_features_with_weights_and_fitted_values(df_engine):
    """Direct fitted values should work when weights and horizon-specific inputs are both used."""
    H = 3
    n = 50
    df_pd = generate_daily_series(1, min_length=n, max_length=n)
    df_pd["weight"] = np.linspace(1.0, 2.0, n)
    df_pd["bookings_horizon_1"] = df_pd["y"] * 0.9
    df_pd["bookings_horizon_2"] = df_pd["y"] * 0.7
    df_pd["bookings_horizon_3"] = df_pd["y"] * 0.5

    if df_engine == "polars":
        train = pl.from_pandas(df_pd).head(n - H)
        freq = "1d"
    else:
        train = df_pd.iloc[:-H]
        freq = "D"

    fcst = MLForecast(models=[LinearRegression()], freq=freq, lags=[1])
    fcst.fit(
        train,
        static_features=[],
        horizons=H,
        horizon_features={
            1: ["bookings_horizon_1"],
            2: ["bookings_horizon_2"],
            3: ["bookings_horizon_3"],
        },
        weight_col="weight",
        fitted=True,
    )
    fitted = fcst.forecast_fitted_values()
    assert fitted.shape[0] > 0
    assert "LinearRegression" in _to_pandas(fitted).columns


@pytest.mark.parametrize("df_engine", ["pandas", "polars"])
def test_horizon_features_transfer_learning_predict(df_engine):
    """Transfer-learning predictions should preserve horizon-specific feature routing."""
    H = 3
    n = 80
    df_pd = generate_daily_series(1, min_length=n, max_length=n)
    df_pd["bookings_horizon_1"] = df_pd["y"] * 0.9
    df_pd["bookings_horizon_2"] = df_pd["y"] * 0.7
    df_pd["bookings_horizon_3"] = df_pd["y"] * 0.5
    df_pd.iloc[-2:, df_pd.columns.get_loc("bookings_horizon_1")] = None
    df_pd.iloc[-1, df_pd.columns.get_loc("bookings_horizon_2")] = None

    exog_cols = [
        "unique_id",
        "ds",
        "bookings_horizon_1",
        "bookings_horizon_2",
        "bookings_horizon_3",
    ]

    if df_engine == "polars":
        df = pl.from_pandas(df_pd)
        base_train = df.head(n - 2 * H)
        transfer_df = df.slice(n - 2 * H, H)
        future = df.tail(H).select(exog_cols)
        freq = "1d"
    else:
        df = df_pd
        base_train = df.iloc[: -2 * H]
        transfer_df = df.iloc[-2 * H : -H]
        future = df.iloc[-H:][exog_cols]
        freq = "D"

    fcst = MLForecast(models=[LinearRegression()], freq=freq, lags=[1])
    fcst.fit(
        base_train,
        static_features=[],
        horizons=H,
        horizon_features={
            1: ["bookings_horizon_1"],
            2: ["bookings_horizon_2"],
            3: ["bookings_horizon_3"],
        },
    )
    preds = _to_pandas(fcst.transfer(transfer_df).predict(h=H, X_df=future))
    assert preds.shape[0] == H
    assert preds["LinearRegression"].notna().all()


def test_horizons_with_target_transforms():
    """Test that sparse horizons work correctly with target transforms.

    This is a regression test for the bug where inverse_transform failed
    because indptr was computed using the requested horizon instead of
    the actual number of predictions (output_horizon).
    """
    from mlforecast.target_transforms import Differences

    df = generate_daily_series(5, min_length=50, max_length=60)

    fcst = MLForecast(
        models=[LinearRegression()],
        freq="D",
        lags=[1, 7, 14],
        target_transforms=[Differences([7])],
    )
    fcst.fit(df, horizons=[7, 14])

    # This should not raise an error about indptr/data size mismatch
    preds = fcst.predict(h=14)

    # Should have 2 predictions per series (h=7 and h=14)
    n_series = df["unique_id"].nunique()
    assert preds.shape[0] == n_series * 2


def test_horizons_cross_validation_with_target_transforms():
    """Test cross_validation with sparse horizons and target transforms.

    This is a regression test for the bug where cross_validation failed
    with sparse horizons because:
    1. inverse_transform used wrong indptr size
    2. result row count check didn't account for sparse output
    """
    from mlforecast.target_transforms import Differences

    df = generate_daily_series(5, min_length=100, max_length=120)

    fcst = MLForecast(
        models=[LinearRegression()],
        freq="D",
        lags=[1, 7, 14],
        target_transforms=[Differences([7])],
    )

    # This should not raise any errors
    cv_results = fcst.cross_validation(
        df,
        n_windows=2,
        h=14,
        horizons=[7, 14],
    )

    # Should have 2 predictions per series per window
    n_series = df["unique_id"].nunique()
    n_windows = 2
    n_horizons = 2  # [7, 14]
    assert cv_results.shape[0] == n_series * n_windows * n_horizons


def test_polars_catboost_cross_validation():
    catboost = pytest.importorskip("catboost")
    df = generate_daily_series(
        3,
        min_length=80,
        max_length=80,
        equal_ends=True,
        engine="polars",
    )
    fcst = MLForecast(
        models=[catboost.CatBoostRegressor(iterations=10, verbose=0)],
        freq="1d",
        lags=[1, 2, 7],
        date_features=["weekday"],
    )

    cv_results = fcst.cross_validation(
        df=df,
        h=7,
        n_windows=2,
        step_size=7,
        refit=False,
    )

    n_series = df["unique_id"].n_unique()
    assert cv_results.shape[0] == n_series * 2 * 7


def test_polars_catboost_horizons_cross_validation():
    catboost = pytest.importorskip("catboost")
    df = generate_daily_series(
        3,
        min_length=100,
        max_length=100,
        equal_ends=True,
        engine="polars",
    )
    fcst = MLForecast(
        models=[catboost.CatBoostRegressor(iterations=10, verbose=0)],
        freq="1d",
        lags=[1, 7, 14],
    )

    cv_results = fcst.cross_validation(
        df=df,
        h=14,
        horizons=[7, 14],
        n_windows=2,
        refit=False,
    )

    n_series = df["unique_id"].n_unique()
    assert cv_results.shape[0] == n_series * 2 * 2


def test_horizons_cross_validation_polars_refit_false_as_numpy():
    df = generate_daily_series(
        4,
        min_length=100,
        max_length=100,
        equal_ends=True,
        engine="polars",
    )
    fcst = MLForecast(
        models=[LinearRegression()],
        freq="1d",
        lags=[1, 7, 14],
    )

    cv_results = fcst.cross_validation(
        df=df,
        n_windows=2,
        h=14,
        horizons=[7, 14],
        refit=False,
        as_numpy=True,
    )

    n_series = df["unique_id"].n_unique()
    assert cv_results.shape[0] == n_series * 2 * 2
    assert "LinearRegression" in cv_results.columns


def test_cross_validation_no_refit_as_numpy_fitted_values():
    df = generate_daily_series(3, min_length=60, max_length=60, equal_ends=True)
    df["x"] = np.random.default_rng(0).normal(size=len(df))
    df["y"] = df["x"]
    fitted = {}
    for as_numpy in (False, True):
        fcst = MLForecast(models=[LinearRegression()], freq="D", lags=[1])
        fcst.cross_validation(
            df,
            n_windows=2,
            h=3,
            static_features=[],
            horizons=3,
            refit=False,
            fitted=True,
            as_numpy=as_numpy,
        )
        assert fcst.ts.as_numpy is as_numpy
        fitted[as_numpy] = fcst.cross_validation_fitted_values()
    pd.testing.assert_frame_equal(fitted[True], fitted[False])
    np.testing.assert_allclose(fitted[True]["LinearRegression"], fitted[True]["y"])


def test_horizon_feature_templates_exclude_untrained_horizons():
    """Columns of untrained horizons must not become shared features."""
    df = generate_daily_series(2, min_length=40, max_length=40, equal_ends=True)
    cols = ["feat_h1", "feat_h2", "feat_h3"]
    df[cols] = np.random.default_rng(0).normal(size=(len(df), 3))
    fcst = MLForecast(models=[LinearRegression()], freq="D", lags=[1])
    fcst.fit(df, static_features=[], horizons=[1, 3], horizon_features=["feat_h{h}"])
    used = {
        h: set(model.feature_names_in_)
        for h, model in fcst.models_["LinearRegression"].items()
    }
    assert used == {1: {"lag1", "feat_h1"}, 3: {"lag1", "feat_h3"}}


def test_fit_with_validate_data_clean():
    """Test that fit with validate_data=True works on clean data without warnings."""
    # Use equal_ends=True to ensure all series have the same length
    df = generate_daily_series(3, min_length=50, max_length=50, equal_ends=True)
    fcst = MLForecast(models=[LinearRegression()], freq="D", lags=[1, 7])

    # Should not produce any warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # Turn warnings into errors
        fcst.fit(df, validate_data=True)

    # Model should be fitted
    assert hasattr(fcst, "models_")
    assert len(fcst.models_) > 0


def test_fit_with_validate_data_duplicates():
    """Test that fit with validate_data=True raises ValueError on duplicates."""
    df = generate_daily_series(3, min_length=50, max_length=100)

    # Add duplicate rows
    duplicate_rows = df.head(5).copy()
    df = pd.concat([df, duplicate_rows], ignore_index=True)

    fcst = MLForecast(models=[LinearRegression()], freq="D", lags=[1, 7])

    # Duplicates are a hard error - raises ValueError and stops execution
    with pytest.raises(ValueError, match="duplicate"):
        fcst.fit(df, validate_data=True)


def test_fit_with_validate_data_missing_dates():
    """Test that fit with validate_data=True warns about missing dates but continues."""
    # Create data with gaps
    df = pd.DataFrame(
        {
            "unique_id": ["A"] * 10 + ["B"] * 8,
            "ds": pd.date_range("2020-01-01", periods=10, freq="D").tolist()
            + [
                pd.Timestamp("2020-01-01"),
                pd.Timestamp("2020-01-02"),
                pd.Timestamp("2020-01-04"),
                pd.Timestamp("2020-01-05"),
                pd.Timestamp("2020-01-06"),
                pd.Timestamp("2020-01-08"),
                pd.Timestamp("2020-01-09"),
                pd.Timestamp("2020-01-10"),
            ],
            "y": list(range(18)),
        }
    )

    fcst = MLForecast(models=[LinearRegression()], freq="D", lags=[1])

    # Should produce error about missing dates
    with pytest.raises(ValueError, match="missing"):
        fcst.fit(df, validate_data=True)


def test_fit_validate_data_default_true():
    """Test that validate_data defaults to True - raises on duplicates by default."""
    # Create data with duplicate rows
    df = generate_daily_series(3, min_length=50, max_length=100)
    duplicate_rows = df.head(5).copy()
    df = pd.concat([df, duplicate_rows], ignore_index=True)

    fcst = MLForecast(models=[LinearRegression()], freq="D", lags=[1, 7])

    # Should raise by default (validate_data=True)
    with pytest.raises(ValueError, match="duplicate"):
        fcst.fit(df)

    # Should succeed when validation is explicitly disabled
    fcst2 = MLForecast(models=[LinearRegression()], freq="D", lags=[1, 7])
    fcst2.fit(df, validate_data=False)
    assert hasattr(fcst2, "models_")


def test_preprocess_with_validate_data():
    """Test that preprocess method honors validate_data parameter."""
    df = pd.DataFrame(
        {
            "unique_id": ["A"] * 10,
            "ds": pd.date_range("2020-01-01", periods=10, freq="D"),
            "y": list(range(10)),
        }
    )

    # Add duplicate rows
    duplicate_rows = df.head(2).copy()
    df = pd.concat([df, duplicate_rows], ignore_index=True)

    fcst = MLForecast(models=[LinearRegression()], freq="D", lags=[1])

    # Should raise ValueError when validate_data=True and duplicates are present
    with pytest.raises(ValueError, match="duplicate"):
        fcst.preprocess(df, validate_data=True)

    # Should not produce warning when validate_data=False (default)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fcst.preprocess(df, validate_data=False)


def test_cross_validation_with_validate_data():
    """Test that cross_validation method honors validate_data parameter."""
    # Create data with gaps
    df = pd.DataFrame(
        {
            "unique_id": ["A"] * 50 + ["B"] * 48,
            "ds": pd.date_range("2020-01-01", periods=50, freq="D").tolist()
            + [
                pd.Timestamp("2020-01-01") + pd.Timedelta(days=i)
                for i in [
                    0,
                    1,
                    3,
                    4,
                    5,
                    6,
                    7,
                    8,
                    9,
                    10,
                    11,
                    12,
                    13,
                    14,
                    15,
                    16,
                    17,
                    18,
                    19,
                    20,
                    21,
                    22,
                    23,
                    24,
                    25,
                    26,
                    27,
                    28,
                    29,
                    30,
                    31,
                    32,
                    33,
                    34,
                    35,
                    36,
                    37,
                    38,
                    39,
                    40,
                    41,
                    42,
                    43,
                    44,
                    45,
                    46,
                    47,
                    49,
                ]
            ],  # Missing day 48
            "y": list(range(98)),
        }
    )

    fcst = MLForecast(models=[LinearRegression()], freq="D", lags=[1])

    # Should produce warning when validate_data=True
    with pytest.raises(ValueError, match="missing"):
        fcst.cross_validation(df, n_windows=2, h=5, validate_data=True)

    # Should not produce warning when validate_data=False
    fcst2 = MLForecast(models=[LinearRegression()], freq="D", lags=[1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fcst2.cross_validation(df, n_windows=2, h=5, validate_data=False)


def test_mlforecast_num_threads_minus_one():
    """Test that MLForecast correctly handles num_threads=-1."""
    import pandas as pd
    from joblib import cpu_count
    from sklearn.linear_model import LinearRegression

    from mlforecast import MLForecast
    from mlforecast.utils import generate_daily_series

    series = generate_daily_series(5, min_length=50, max_length=100, equal_ends=True)

    mlf_multi = MLForecast(
        models=[LinearRegression()],
        freq="D",
        lags=[1, 2, 3],
        num_threads=-1,
    )
    assert mlf_multi.ts.num_threads == cpu_count()
    assert mlf_multi.ts.num_threads >= 1

    # Verify it works in fit and predict
    mlf_multi.fit(series)
    preds_multi = mlf_multi.predict(h=7)
    assert preds_multi is not None
    assert len(preds_multi) > 0

    # Compare with num_threads=1
    mlf_single = MLForecast(
        models=[LinearRegression()],
        freq="D",
        lags=[1, 2, 3],
        num_threads=1,
    )
    mlf_single.fit(series)
    preds_single = mlf_single.predict(h=7)

    pd.testing.assert_frame_equal(preds_multi, preds_single)


def test_transfer_learning_uids():
    train_a = generate_daily_series(3, min_length=50, max_length=50)
    train_b = generate_daily_series(
        2, min_length=50, max_length=50, n_static_features=0
    )
    # Make sure train_b has different uids
    train_b["unique_id"] = train_b["unique_id"].cat.rename_categories(
        {c: f"new_{c}" for c in train_b["unique_id"].cat.categories}
    )

    fcst = MLForecast(
        models=[LinearRegression()],
        freq="D",
        lags=[1, 2, 3],
    )
    fcst.fit(train_a)
    original_ts = fcst.ts
    original_uids = set(fcst.ts.uids)
    assert len(original_uids) == 3

    tgt = fcst.transfer(train_b)
    tgt.predict(h=5)
    assert set(tgt.ts.uids) == set(train_b["unique_id"].unique())
    assert tgt.models_ is not fcst.models_
    assert tgt.models_["LinearRegression"] is fcst.models_["LinearRegression"]
    assert fcst.ts is original_ts
    assert set(fcst.ts.uids) == original_uids


def test_mlflow_wrapper_new_df_keeps_model_state():
    pytest.importorskip("mlflow")
    from mlforecast.flavor import _MLForecastModelWrapper

    src = generate_daily_series(3, min_length=50, max_length=50)
    tgt = generate_daily_series(2, min_length=50, max_length=50, seed=1)
    src["unique_id"] = src["unique_id"].astype(str)
    tgt["unique_id"] = "new_" + tgt["unique_id"].astype(str)
    fcst = MLForecast(models=LinearRegression(), freq="D", lags=[1, 2])
    fcst.fit(src[["unique_id", "ds", "y"]])
    wrapper = _MLForecastModelWrapper(fcst)
    expected = wrapper.predict(pd.DataFrame([{"h": 3}]))
    transferred = wrapper.predict(
        pd.DataFrame([{"h": 3, "new_df": tgt[["unique_id", "ds", "y"]].to_dict()}])
    )
    assert set(transferred["unique_id"]) == set(tgt["unique_id"])
    pd.testing.assert_frame_equal(wrapper.predict(pd.DataFrame([{"h": 3}])), expected)


def test_transfer_predict_unseen_ids_raises():
    train_a = generate_daily_series(
        3, min_length=50, max_length=50, n_static_features=0
    )
    train_b = generate_daily_series(
        2, min_length=50, max_length=50, n_static_features=0
    )
    train_b["unique_id"] = train_b["unique_id"].cat.rename_categories(
        {c: f"new_{c}" for c in train_b["unique_id"].cat.categories}
    )

    fcst = MLForecast(
        models=[LinearRegression()],
        freq="D",
        lags=[1, 2, 3],
    )
    fcst.fit(train_a)

    with pytest.raises(ValueError, match="weren't seen during training"):
        fcst.transfer(train_b).predict(h=5, ids=["id_0"])


@pytest.mark.parametrize("n_source", [2, 3])
def test_transfer_without_method_then_intervals_raises(n_source):
    train_a = generate_daily_series(
        n_source, min_length=50, max_length=50, n_static_features=0
    )
    train_b = generate_daily_series(
        2, min_length=50, max_length=50, n_static_features=0
    )
    train_b["unique_id"] = train_b["unique_id"].cat.rename_categories(
        {c: f"new_{c}" for c in train_b["unique_id"].cat.categories}
    )

    fcst = MLForecast(
        models=[LinearRegression()],
        freq="D",
        lags=[1, 2, 3],
    )
    fcst.fit(train_a, prediction_intervals=PredictionIntervals(n_windows=2, h=5))
    expected = fcst.predict(h=5, level=[90])
    tgt = fcst.transfer(train_b)
    tgt.predict(h=5)

    pd.testing.assert_frame_equal(fcst.predict(h=5, level=[90]), expected)
    with pytest.raises(ValueError, match="has no prediction intervals for its"):
        tgt.predict(h=5, level=[90])


def test_transfer_learning_subset_predict_keeps_full_transform_state():
    """Subset forecasts after transfer learning shouldn't persist subset-mutated transforms."""
    train_a = generate_daily_series(
        2, min_length=60, max_length=60, n_static_features=0
    )
    train_b = generate_daily_series(
        2, min_length=60, max_length=60, n_static_features=0
    )
    train_b["unique_id"] = train_b["unique_id"].cat.rename_categories(
        {c: f"new_{c}" for c in train_b["unique_id"].cat.categories}
    )

    fcst = MLForecast(
        models=[LinearRegression()],
        freq="D",
        lags=[1],
        lag_transforms={1: [ExpandingMean()]},
    )
    fcst.fit(train_a)
    expected_uids = set(train_b["unique_id"].unique())
    subset_id = [next(iter(expected_uids))]

    tgt = fcst.transfer(train_b)
    tgt.predict(h=3, ids=subset_id)
    preds = tgt.predict(h=3)
    assert set(preds["unique_id"].unique()) == expected_uids


def test_transfer_learning_with_sparse_horizons():
    """Regression test: _horizons must be propagated to new_ts during transfer learning.

    Previously, transfer learning created a fresh TimeSeries object without copying
    _horizons, causing a KeyError when sparse horizons (e.g. [3, 10]) were used.
    """
    train_a = generate_daily_series(
        3, min_length=50, max_length=50, n_static_features=0
    )
    train_b = generate_daily_series(
        3, min_length=50, max_length=50, n_static_features=0
    )
    train_b["unique_id"] = train_b["unique_id"].cat.rename_categories(
        {c: f"new_{c}" for c in train_b["unique_id"].cat.categories}
    )

    fcst = MLForecast(
        models=[LinearRegression()],
        freq="D",
        lags=[1, 2, 3],
    )
    fcst.fit(train_a, horizons=[3, 10])

    preds = fcst.transfer(train_b).predict(h=10)

    n_series = train_b["unique_id"].nunique()
    # Only horizons 3 and 10 should be returned
    assert preds.shape[0] == n_series * 2
    assert set(preds["unique_id"].unique()) == set(train_b["unique_id"].unique())


def test_transfer_learning_intervals():
    """Transfer learning with level= should produce valid prediction intervals."""
    train_ab = generate_daily_series(
        4, min_length=50, max_length=50, n_static_features=0
    )
    train_ef = generate_daily_series(
        2, min_length=50, max_length=50, n_static_features=0
    )
    train_ef["unique_id"] = train_ef["unique_id"].cat.rename_categories(
        {c: f"transfer_{c}" for c in train_ef["unique_id"].cat.categories}
    )

    fcst = MLForecast(models=[LinearRegression()], freq="D", lags=[1, 2, 3])
    fcst.fit(train_ab, prediction_intervals=PredictionIntervals(n_windows=2, h=1))

    saved_calibration = fcst._calibration_

    preds = fcst.transfer(train_ef, Recalibration()).predict(h=5, level=[80, 95])

    # interval columns exist
    assert "LinearRegression-lo-80" in preds.columns
    assert "LinearRegression-hi-80" in preds.columns
    assert "LinearRegression-lo-95" in preds.columns
    assert "LinearRegression-hi-95" in preds.columns

    # lo <= point <= hi
    pd_preds = _to_pandas(preds)
    assert (pd_preds["LinearRegression-lo-80"] <= pd_preds["LinearRegression"]).all()
    assert (pd_preds["LinearRegression"] <= pd_preds["LinearRegression-hi-80"]).all()

    # the source state is not adapted in place
    assert fcst._calibration_ is saved_calibration
    assert fcst._transfer_ is None


def test_cv_refit_false_level_without_prediction_intervals_warns_once():
    train_ab = generate_daily_series(
        3, min_length=50, max_length=50, n_static_features=0
    )
    fcst = MLForecast(models=[LinearRegression()], freq="D", lags=[1, 2, 3])
    with pytest.warns(UserWarning, match="rerun the `fit`") as record:
        fcst.cross_validation(train_ab, n_windows=3, h=5, refit=False, level=[80])
    assert sum("rerun the `fit`" in str(w.message) for w in record) == 1


def test_cross_validation_with_horizon_features(horizon_features_data):
    """cross_validation() should work correctly with horizon_features."""
    data = horizon_features_data
    H, freq = data["H"], data["freq"]
    train = data["train"]
    fcst = MLForecast(models=[LinearRegression()], freq=freq, lags=[1])
    cv = fcst.cross_validation(
        train,
        n_windows=2,
        h=H,
        static_features=[],
        horizons=H,
        horizon_features=data["horizon_features"],
    )
    cv_pd = _to_pandas(cv)
    assert cv_pd.shape[0] > 0
    assert "LinearRegression" in cv_pd.columns
    assert cv_pd["LinearRegression"].notna().all()


def test_horizon_features_all_horizon_specific():
    """Fit and predict should work when every exog column is horizon-specific (no common_exog)."""
    H = 2
    n = 40
    df = generate_daily_series(1, min_length=n, max_length=n)
    df["feat_h1"] = df["y"] * 0.8
    df["feat_h2"] = df["y"] * 0.6
    exog_cols = ["unique_id", "ds", "feat_h1", "feat_h2"]
    train = df.iloc[:-H]
    future = df.iloc[-H:][exog_cols]

    fcst = MLForecast(models=[LinearRegression()], freq="D", lags=[1])
    fcst.fit(
        train,
        static_features=[],
        horizons=H,
        horizon_features={1: ["feat_h1"], 2: ["feat_h2"]},
    )
    assert fcst.ts._horizon_feature_cols(1) == ["feat_h1", "lag1"]
    assert fcst.ts._horizon_feature_cols(2) == ["feat_h2", "lag1"]
    preds = fcst.predict(h=H, X_df=future)
    assert _to_pandas(preds).shape[0] == H
    assert _to_pandas(preds)["LinearRegression"].notna().all()


@pytest.mark.parametrize("df_engine", ["pandas", "polars"])
def test_horizon_feature_templates_no_matches(df_engine):
    """A template that matches no columns should raise ValueError."""
    H = 2
    df = generate_daily_series(1, min_length=30, max_length=30, engine=df_engine)
    if df_engine == "polars":
        df = df.with_columns(pl.lit(1.0).alias("some_feature"))
        freq = "1d"
    else:
        df = df.copy()
        df["some_feature"] = 1.0
        freq = "D"
    fcst = MLForecast(models=[LinearRegression()], freq=freq, lags=[1])
    with pytest.raises(ValueError, match="No dynamic exogenous columns matched"):
        fcst.fit(
            df,
            static_features=[],
            horizons=H,
            horizon_features=["nonexistent_{h}"],
        )


def test_horizon_features_save_load_templates(horizon_features_data):
    """Save/load round-trip should preserve horizon_features_ when fit via templates."""
    data = horizon_features_data
    H, freq = data["H"], data["freq"]
    train, future = data["train"], data["future"]

    fcst = MLForecast(models=[LinearRegression()], freq=freq, lags=[1])
    fcst.fit(
        train,
        static_features=[],
        horizons=H,
        horizon_features=["bookings_horizon_{h}"],
    )
    preds = _to_pandas(fcst.predict(h=H, X_df=future))

    with tempfile.TemporaryDirectory() as tmpdir:
        savedir = Path(tmpdir) / "fcst"
        savedir.mkdir()
        fcst.save(savedir)
        loaded = MLForecast.load(savedir)

    assert loaded.horizon_features_ == fcst.horizon_features_
    preds_loaded = _to_pandas(loaded.predict(h=H, X_df=future))
    pd.testing.assert_frame_equal(preds, preds_loaded)

    # Loaded model should still validate missing horizon features
    if isinstance(future, pl.DataFrame):
        future_missing = future.drop("bookings_horizon_2")
    else:
        future_missing = future.drop(columns=["bookings_horizon_2"])
    with pytest.raises(ValueError, match="X_df is missing future values"):
        loaded.predict(h=H, X_df=future_missing)


@pytest.mark.parametrize("df_engine", ["pandas", "polars"])
def test_horizon_feature_templates_conflicting_patterns(df_engine):
    """A column matching two templates at different horizon numbers should raise ValueError."""
    H = 2
    # "feat_1_h2" matches "feat_{h}_h2" -> h=1 AND "feat_1_h{h}" -> h=2 (conflicting)
    col_name = "feat_1_h2"
    df = generate_daily_series(1, min_length=30, max_length=30, engine=df_engine)
    if df_engine == "polars":
        df = df.with_columns(pl.lit(1.0).alias(col_name))
        freq = "1d"
    else:
        df = df.copy()
        df[col_name] = 1.0
        freq = "D"
    fcst = MLForecast(models=[LinearRegression()], freq=freq, lags=[1])
    with pytest.raises(
        ValueError, match="matches multiple horizon templates with conflicting horizons"
    ):
        fcst.fit(
            df,
            static_features=[],
            horizons=H,
            horizon_features=["feat_{h}_h2", "feat_1_h{h}"],
        )


def test_predict_x_df_missing_horizon_features(horizon_features_data):
    """predict() should raise a clear error when X_df is missing a horizon-specific feature."""
    data = horizon_features_data
    H, freq = data["H"], data["freq"]
    train, future = data["train"], data["future"]

    fcst = MLForecast(models=[LinearRegression()], freq=freq, lags=[1])
    fcst.fit(
        train,
        static_features=[],
        horizons=H,
        horizon_features=data["horizon_features"],
    )
    if isinstance(future, pl.DataFrame):
        future_missing = future.drop("bookings_horizon_2")
    else:
        future_missing = future.drop(columns=["bookings_horizon_2"])

    with pytest.raises(ValueError, match="X_df is missing future values"):
        fcst.predict(h=H, X_df=future_missing)


def test_forecast_fitted_values_mutation_isolation():
    # the returned frame must not share buffers with the cached fitted
    # values; in-place mutation by the caller must not corrupt later calls
    series = generate_daily_series(2, min_length=50, max_length=50)
    fcst = MLForecast(models=[LinearRegression()], freq="D", lags=[1])
    fcst.fit(series, fitted=True)
    res1 = fcst.forecast_fitted_values()
    expected = res1.copy(deep=True)
    # .loc writes into the existing buffers (unlike column assignment, which
    # replaces them), so this catches buffer sharing with the cache
    res1.loc[:, "LinearRegression"] = -1.0
    res1.loc[:, "h"] = -5
    res2 = fcst.forecast_fitted_values()
    pd.testing.assert_frame_equal(res2, expected)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_predict_warns_on_null_exog(engine):
    series = generate_daily_series(2, engine=engine)
    if engine == "polars":
        series = series.with_columns(pl.lit(1.0).alias("ex1"))
        freq = "1d"
    else:
        series = series.assign(ex1=1.0)
        freq = "D"
    # NaN-tolerant model so predict survives past the warning
    fcst = MLForecast(
        models=[HistGradientBoostingRegressor(max_iter=5)],
        freq=freq,
        lags=[1],
    )
    fcst.fit(series, static_features=[])
    future = fcst.make_future_dataframe(2)
    if engine == "polars":
        future = future.with_columns(
            pl.Series("ex1", [1.0, None, 2.0, None], dtype=pl.Float64)
        )
    else:
        future["ex1"] = [1.0, np.nan, 2.0, np.nan]
    with pytest.warns(UserWarning, match="Found null values in ex1"):
        fcst.predict(2, X_df=future)


@pytest.fixture(scope="module")
def aux_cols_series():
    # three static features: two get dropped explicitly below, one must survive
    return generate_daily_series(
        n_series=20,
        min_length=100,
        max_length=200,
        n_static_features=3,
        static_as_categorical=False,
        equal_ends=True,
    )


def _statics(df):
    return df.columns.drop(["unique_id", "ds", "y"]).tolist()


class _FeatureRecorder(BaseEstimator):
    def fit(self, X, y=None):  # noqa: ARG002
        self.fit_feature_names_ = list(X.columns)
        return self

    def predict(self, X):
        self.predict_feature_names_ = list(X.columns)
        return np.zeros(len(X))


def _with_dynamic(df, seed=0):
    rng = np.random.default_rng(seed)
    return df.assign(
        promo=rng.integers(0, 2, df.shape[0]), aux=rng.normal(size=df.shape[0])
    )


def _future_dynamic(fcst, h, seed=1):
    future = fcst.make_future_dataframe(h)
    rng = np.random.default_rng(seed)
    future = ufp.assign_columns(future, "promo", rng.integers(0, 2, future.shape[0]))
    return ufp.assign_columns(future, "aux", rng.normal(size=future.shape[0]))


def test_non_feature_cols_default_keeps_keys(aux_cols_series):
    statics = _statics(aux_cols_series)
    fcst = MLForecast(
        models=LinearRegression(),
        freq="D",
        lags=[1],
        lag_transforms={1: [RollingMean(7, bucket_by=[statics[0]])]},
    )
    fcst.fit(aux_cols_series, static_features=statics)
    assert statics[0] in fcst.ts.features_order_
    assert any("rolling_mean" in f for f in fcst.ts.features_order_)


def test_non_feature_cols_explicit_list(aux_cols_series):
    statics = _statics(aux_cols_series)
    fcst = MLForecast(models=LinearRegression(), freq="D", lags=[1, 7])
    fcst.fit(aux_cols_series, static_features=statics, non_feature_cols=statics[:2])
    assert not set(statics[:2]) & set(fcst.ts.features_order_)
    assert statics[2] in fcst.ts.features_order_
    # not remembered: fitting again without it makes them features again
    fcst.fit(aux_cols_series, static_features=statics)
    assert set(statics) <= set(fcst.ts.features_order_)


def test_non_feature_cols_predict_excludes_column(aux_cols_series):
    statics = _statics(aux_cols_series)
    fcst = MLForecast(
        models={"rec": _FeatureRecorder()},
        freq="D",
        lags=[1],
        lag_transforms={1: [RollingMean(7, bucket_by=[statics[0]])]},
    )
    fcst.fit(aux_cols_series, static_features=statics, non_feature_cols=[statics[0]])
    preds = fcst.predict(3)
    assert statics[0] not in fcst.models_["rec"].fit_feature_names_
    assert statics[0] not in fcst.models_["rec"].predict_feature_names_
    assert statics[0] not in preds.columns


def test_non_feature_cols_cross_validation(aux_cols_series):
    statics = _statics(aux_cols_series)
    fcst = MLForecast(
        models={"rec": _FeatureRecorder()},
        freq="D",
        lags=[1, 7],
        lag_transforms={1: [RollingMean(7, bucket_by=[statics[0]])]},
    )
    cv_result = fcst.cross_validation(
        aux_cols_series,
        n_windows=2,
        h=7,
        static_features=statics,
        non_feature_cols=[statics[0]],
    )
    assert statics[0] not in cv_result.columns
    for models in fcst.cv_models_:
        assert statics[0] not in models["rec"].fit_feature_names_


@pytest.mark.parametrize("dtype", ["str", "category", "polars"])
def test_non_numeric_key_feature_warns(dtype):
    series = generate_daily_series(4, min_length=20, max_length=20)
    series["brand"] = np.where(series["unique_id"].cat.codes % 2 == 0, "A", "B")
    freq = "D"
    if dtype == "category":
        series["brand"] = series["brand"].astype("category")
    elif dtype == "polars":
        series = pl.from_pandas(series.astype({"unique_id": str}))
        freq = "1d"
    fcst = MLForecast(
        models=[],
        freq=freq,
        lag_transforms={1: [RollingMean(3, bucket_by=["brand"])]},
    )
    with pytest.warns(UserWarning, match=r"non_feature_cols=\['brand'\]"):
        fcst.preprocess(series, static_features=["brand"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fcst.preprocess(series, static_features=["brand"], non_feature_cols=["brand"])


def test_load_transform_with_partition_by_warns():
    tfm = RollingMean(3, bucket_by=["brand"])
    state = dict(tfm.__getstate__())
    state["partition_by"] = state.pop("bucket_by")
    old = RollingMean.__new__(RollingMean)
    with pytest.warns(UserWarning, match="Please refit it"):
        old.__setstate__(state)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pickle.loads(pickle.dumps(tfm))


@pytest.mark.parametrize(
    "value",
    [True, False, "static_0", ("static_0",), {"static_0"}, {"static_0": False}],
)
def test_non_feature_cols_rejects_non_lists(aux_cols_series, value):
    fcst = MLForecast(models=LinearRegression(), freq="D", lags=[1])
    with pytest.raises(TypeError, match="takes a list of column names"):
        fcst.fit(aux_cols_series, non_feature_cols=value)


@pytest.mark.parametrize(
    "cols, match",
    [
        (["nonexistent_column"], "are not in the data"),
        (["lag1"], "are not in the data"),
        (["unique_id"], "never features"),
        (["ds"], "never features"),
        (["y"], "never features"),
        (["w"], "never features"),
    ],
)
def test_non_feature_cols_rejects_invalid_names(aux_cols_series, cols, match):
    fcst = MLForecast(models=LinearRegression(), freq="D", lags=[1])
    with pytest.raises(ValueError, match=match):
        fcst.fit(aux_cols_series.assign(w=1.0), weight_col="w", non_feature_cols=cols)


@pytest.mark.parametrize("kwarg", ["drop_auxiliary_columns", "non_feature_cols"])
def test_non_feature_cols_not_a_constructor_argument(kwarg):
    with pytest.raises(TypeError, match=kwarg):
        MLForecast(models=LinearRegression(), freq="D", **{kwarg: ["static_0"]})


def test_non_feature_cols_dynamic_key_still_required(aux_cols_series):
    df = _with_dynamic(aux_cols_series)
    statics = _statics(aux_cols_series)
    fcst = MLForecast(
        models=LinearRegression(),
        freq="D",
        lags=[1],
        lag_transforms={1: [ExpandingMean(bucket_by=["unique_id", "promo"])]},
    )
    fcst.fit(df, static_features=statics, non_feature_cols=["promo", "aux"])
    assert "promo" not in fcst.ts.features_order_
    assert "aux" not in fcst.ts.features_order_
    future = _future_dynamic(fcst, 2)
    with pytest.raises(ValueError, match=r"missing.*\['promo'\]"):
        fcst.predict(2, X_df=future.drop(columns="promo"))
    # aux isn't a key, so it isn't required
    fcst.predict(2, X_df=future.drop(columns="aux"))


def test_non_feature_cols_excluded_from_horizon_templates(aux_cols_series):
    rng = np.random.default_rng(0)
    df = aux_cols_series.assign(
        **{f"f_h{i}": rng.normal(size=aux_cols_series.shape[0]) for i in (1, 2, 3)}
    )
    statics = _statics(aux_cols_series)
    fcst = MLForecast(models=LinearRegression(), freq="D", lags=[1])
    kwargs = dict(static_features=statics, horizons=2, horizon_features=["f_h{h}"])
    with pytest.raises(ValueError, match="'f_h3' maps to horizon 3"):
        fcst.fit(df, **kwargs)
    fcst.fit(df, **kwargs, non_feature_cols=["f_h3"])
    assert fcst.horizon_features_ == {1: ["f_h1"], 2: ["f_h2"]}
    assert "f_h3" not in fcst.ts.features_order_


def test_non_feature_cols_transfer(aux_cols_series):
    statics = _statics(aux_cols_series)
    fcst = MLForecast(
        models=LinearRegression(),
        freq="D",
        lags=[1],
        lag_transforms={1: [RollingMean(7, bucket_by=[statics[0]])]},
    )
    df = aux_cols_series.assign(note=1.0)
    fcst.fit(df, static_features=statics, non_feature_cols=[statics[0], "note"])
    new = df[df["unique_id"].isin(["id_00", "id_01"])]
    transferred = fcst.transfer(new)
    assert transferred.ts.non_feature_cols == [statics[0], "note"]
    assert transferred.predict(3).shape[0] == 6
    # a non-feature column that isn't a key isn't required
    transferred = fcst.transfer(new.drop(columns="note"))
    assert transferred.ts.non_feature_cols == [statics[0]]
    assert transferred.predict(3).shape[0] == 6
    with pytest.raises(ValueError, match="must be static features or be provided"):
        fcst.transfer(new.drop(columns=statics[0]))
    # nor is a static one
    fcst.fit(aux_cols_series, static_features=statics, non_feature_cols=statics[:2])
    transferred = fcst.transfer(new.drop(columns=["note", statics[1]]))
    assert transferred.ts.non_feature_cols == [statics[0]]
    assert transferred.ts.static_features == [statics[0], statics[2]]
    assert transferred.predict(3).shape[0] == 6


def test_non_feature_cols_failed_refit_keeps_settings(aux_cols_series):
    statics = _statics(aux_cols_series)
    fcst = MLForecast(models=LinearRegression(), freq="D", lags=[1])
    fcst.fit(aux_cols_series, static_features=statics)
    with pytest.raises(ValueError, match="are not in the data"):
        fcst.fit(aux_cols_series, static_features=[], non_feature_cols=["nope"])
    assert fcst.ts.static_features == statics


def test_non_feature_cols_kept_by_history_warmup(aux_cols_series):
    statics = _statics(aux_cols_series)
    fcst = MLForecast(
        models=LinearRegression(),
        freq="D",
        lags=[1],
        lag_transforms={1: [RollingMean(7, bucket_by=[statics[0]])]},
    )
    df = aux_cols_series.assign(note=1.0)
    fcst.fit(df, static_features=statics, non_feature_cols=[statics[0], "note"])
    expected = fcst.predict(3)
    features = fcst.ts.features_order_
    fcst.history_warmup(df, static_features=statics)
    assert fcst.ts.features_order_ == features
    pd.testing.assert_frame_equal(fcst.predict(3), expected)
    fcst.history_warmup(df.drop(columns="note"), static_features=statics)
    assert fcst.ts.features_order_ == features
    fcst.history_warmup(df, static_features=statics, non_feature_cols=[])
    assert {statics[0], "note"} <= set(fcst.ts.features_order_)


def test_non_feature_cols_skipped_in_null_warning(aux_cols_series):
    statics = _statics(aux_cols_series)
    df = aux_cols_series.copy()
    df[statics[0]] = df[statics[0]].where(df["unique_id"] != "id_00")
    fcst = MLForecast(models=LinearRegression(), freq="D", lags=[1])
    fcst.fit(df, static_features=statics, non_feature_cols=[statics[0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fcst.predict(2)


def test_non_feature_key_skipped_in_x_df_null_warning(aux_cols_series):
    df = _with_dynamic(aux_cols_series).drop(columns="aux")
    statics = _statics(aux_cols_series)
    fcst = MLForecast(
        models=HistGradientBoostingRegressor(max_iter=5),
        freq="D",
        lags=[1],
        lag_transforms={1: [ExpandingMean(bucket_by=["unique_id", "promo"])]},
    )
    fcst.fit(df, static_features=statics, non_feature_cols=["promo"])
    future = _future_dynamic(fcst, 2).drop(columns="aux").astype({"promo": float})
    future.loc[0, "promo"] = np.nan
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fcst.predict(2, X_df=future)
    null_cols = [
        c
        for w in caught
        if str(w.message).startswith("Found null values in ")
        for c in str(w.message)[len("Found null values in ") : -1].split(", ")
    ]
    assert null_cols
    assert "promo" not in null_cols


def test_x_df_coverage_checked_without_future_inputs(aux_cols_series):
    df = _with_dynamic(aux_cols_series)
    statics = _statics(aux_cols_series)
    fcst = MLForecast(models=LinearRegression(), freq="D", lags=[1])
    fcst.fit(df, static_features=statics, non_feature_cols=["promo", "aux"])
    future = _future_dynamic(fcst, 3)
    with pytest.raises(ValueError, match="Found missing inputs in X_df"):
        fcst.predict(3, X_df=future.iloc[1:])


@pytest.mark.parametrize("with_static", [False, True])
@pytest.mark.parametrize("non_feature_cols", [[], ["promo"]])
def test_forecast_fitted_values_with_dynamic_key(
    aux_cols_series, non_feature_cols, with_static
):
    df = _with_dynamic(aux_cols_series)
    df = df[df["unique_id"].isin(["id_00", "id_01"])]
    df = df.groupby("unique_id", observed=True).tail(40).drop(columns="aux")
    statics = _statics(aux_cols_series)
    key = statics[:1] if with_static else []
    fcst = MLForecast(
        models=HistGradientBoostingRegressor(max_iter=5),
        freq="D",
        lags=[1],
        lag_transforms={1: [RollingMean(3, bucket_by=["unique_id", *key, "promo"])]},
    )
    fcst.fit(
        df, static_features=statics, non_feature_cols=non_feature_cols, fitted=True
    )
    with pytest.warns(UserWarning, match="on demand"):
        res = fcst.forecast_fitted_values(h=2)
    # the last fitted value matches predicting from two steps before it
    last = res.iloc[-1]
    hist = df[df["ds"] <= last["ds"] - pd.Timedelta(days=2)]
    future = df[df["ds"].between(hist["ds"].max(), last["ds"], inclusive="right")]
    preds = fcst.transfer(hist).predict(2, X_df=future[["unique_id", "ds", "promo"]])
    pred = preds[
        (preds["unique_id"] == last["unique_id"]) & (preds["ds"] == last["ds"])
    ]
    np.testing.assert_allclose(
        pred["HistGradientBoostingRegressor"], last["HistGradientBoostingRegressor"]
    )


def test_forecast_fitted_values_skips_origins_with_nan_steps():
    # promo=1 rows only get a rolling mean after 3 of them, so a step of an
    # origin can land on a NaN feature even when its first step doesn't
    rows = []
    for uid, n in [("s0", 37), ("s1", 40), ("s2", 45)]:
        promo = np.zeros(n, dtype=int)
        promo[::5] = 1
        rows.append(
            pd.DataFrame(
                {
                    "unique_id": uid,
                    "ds": pd.date_range(end="2024-03-01", periods=n, freq="D"),
                    "y": np.arange(n, dtype=float),
                    "promo": promo,
                    "brand": int(uid[-1]),
                }
            )
        )
    df = pd.concat(rows, ignore_index=True)
    fcst = MLForecast(
        models=LinearRegression(),
        freq="D",
        lag_transforms={1: [RollingMean(3, bucket_by=["unique_id", "promo", "brand"])]},
    )
    fcst.fit(df, static_features=["brand"], fitted=True)
    res = fcst.forecast_fitted_values(h=2)
    assert not res.empty
    assert res.notna().all().all()
    last = res.iloc[-1]
    series = df[df["unique_id"] == last["unique_id"]]
    hist = series[series["ds"] <= last["ds"] - pd.Timedelta(days=2)]
    future = series[series["ds"].between(hist["ds"].max(), last["ds"], "right")]
    preds = fcst.transfer(hist).predict(2, X_df=future[["unique_id", "ds", "promo"]])
    np.testing.assert_allclose(
        preds["LinearRegression"].iloc[-1], last["LinearRegression"]
    )


@pytest.mark.parametrize(
    "id_dtype",
    [
        "category",
        pl.Categorical(),
        pl.Categorical("lexical"),
        pl.Enum(["id_2", "id_0", "id_1"]),
    ],
    ids=["pandas_category", "polars_physical", "polars_lexical", "polars_enum"],
)
def test_forecast_fitted_values_h_keeps_id_dtype(id_dtype):
    df = generate_daily_series(3, min_length=30, max_length=40)
    if id_dtype == "category":
        freq = "D"
    else:
        freq = "1d"
        df = pl.from_pandas(df).with_columns(
            pl.col("unique_id").cast(pl.String).cast(id_dtype)
        )
    fcst = MLForecast(models=LinearRegression(), freq=freq, lags=[1, 2])
    fcst.fit(df, fitted=True)
    h1 = fcst.forecast_fitted_values(h=1)
    h2 = fcst.forecast_fitted_values(h=2)
    assert h2["unique_id"].dtype == h1["unique_id"].dtype
    if isinstance(id_dtype, pl.Categorical):
        assert h2["unique_id"].dtype.ordering == id_dtype.ordering
    first_ids = lambda res: ufp.counts_by_id(res, "unique_id")["unique_id"]
    assert list(first_ids(h2)) == list(first_ids(h1))


def _int_ds(df):
    return df.assign(ds=df.groupby("unique_id", observed=True).cumcount() + 1)


def _freq(engine, int_ds=False):
    return 1 if int_ds else ("D" if engine == "pandas" else "1d")


def _on_demand_fit_frame(engine, ids="category", int_ds=False):
    df = generate_daily_series(3, min_length=30, max_length=40)
    if ids == "object":
        df["unique_id"] = df["unique_id"].astype(object)
    if int_ds:
        df = _int_ds(df)
    if engine == "polars":
        df = pl.from_pandas(df).with_columns(
            pl.col("unique_id").cast(pl.String).cast(pl.Categorical)
        )
    return df


def _pd_superset(df):
    extra = df[df["unique_id"] == "id_0"].assign(unique_id="id_extra")
    return pd.concat([df.astype({"unique_id": object}), extra], ignore_index=True)


def _pl_superset(df):
    extra = df.filter(pl.col("unique_id") == "id_0").with_columns(
        pl.lit("id_extra").cast(pl.Categorical).alias("unique_id")
    )
    return pl.concat([df, extra])


@pytest.mark.parametrize(
    "engine, fit_kwargs, make_train",
    [
        ("pandas", {}, lambda df: df.astype({"unique_id": str})),
        ("pandas", {"ids": "object"}, lambda df: df.astype({"unique_id": "string"})),
        ("pandas", {"ids": "object"}, lambda df: df.astype({"unique_id": "category"})),
        ("pandas", {}, lambda df: df.astype({"ds": "datetime64[us]"})),
        ("pandas", {"int_ds": True}, lambda df: df.astype({"ds": "int32"})),
        (
            "pandas",
            {},
            lambda df: df[df["unique_id"] != "id_0"].assign(
                unique_id=lambda d: d["unique_id"].cat.remove_unused_categories()
            ),
        ),
        ("pandas", {}, _pd_superset),
        ("polars", {}, lambda df: df.with_columns(pl.col("unique_id").cast(pl.String))),
        (
            "polars",
            {},
            lambda df: df.with_columns(pl.col("ds").cast(pl.Datetime("us"))),
        ),
        (
            "polars",
            {"int_ds": True},
            lambda df: df.with_columns(pl.col("ds").cast(pl.Int32)),
        ),
        ("polars", {}, _pl_superset),
    ],
)
def test_forecast_fitted_values_h_casts_train_df_id_and_time(
    engine, fit_kwargs, make_train
):
    df = _on_demand_fit_frame(engine, **fit_kwargs)
    fcst = MLForecast(
        models=LinearRegression(),
        freq=_freq(engine, fit_kwargs.get("int_ds", False)),
        lags=[1, 7],
    )
    fcst.fit(df, fitted=True, cache_train_df=False)
    train = make_train(df)
    expected = fcst.forecast_fitted_values(h=2, train_df=df)
    got = fcst.forecast_fitted_values(h=2, train_df=train)
    if engine == "polars":
        assert got.schema == expected.schema
        expected, got = (
            x.with_columns(pl.col("unique_id").cast(pl.String)).to_pandas()
            for x in (expected, got)
        )
    ids = {str(uid) for uid in train["unique_id"].to_list()}
    expected = expected[expected["unique_id"].astype(str).isin(ids)]
    pd.testing.assert_frame_equal(got, expected.reset_index(drop=True))


def _digit_ids(df):
    return df.assign(unique_id=df["unique_id"].astype(str).str[-1])


def _localize(tz):
    return lambda df: df.assign(ds=df["ds"].dt.tz_localize(tz))


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize(
    "make_fit, make_train",
    [
        (lambda df: df, _localize("UTC")),
        (_localize("UTC"), lambda df: df),
        (lambda df: df, _int_ds),
        (_int_ds, lambda df: _int_ds(df).astype({"ds": "float64"})),
        (_digit_ids, lambda df: _digit_ids(df).astype({"unique_id": int})),
        (lambda df: _digit_ids(df).astype({"unique_id": int}), _digit_ids),
    ],
    ids=[
        "naive-utc",
        "utc-naive",
        "datetime-int",
        "int-float",
        "str-int",
        "int-str",
    ],
)
def test_forecast_fitted_values_h_rejects_other_dtype(engine, make_fit, make_train):
    df = generate_daily_series(2, min_length=30, max_length=30)
    fit_df, train = make_fit(df), make_train(df)
    int_ds = pd.api.types.is_integer_dtype(fit_df["ds"])
    if engine == "polars":
        fit_df, train = pl.from_pandas(fit_df), pl.from_pandas(train)
    fcst = MLForecast(
        models=LinearRegression(),
        freq=_freq(engine, int_ds),
        lags=[1],
    )
    fcst.fit(fit_df, fitted=True, cache_train_df=False)
    with pytest.raises(ValueError, match="dtypes used in `fit`"):
        fcst.forecast_fitted_values(h=2, train_df=train)


@pytest.mark.parametrize(
    "make_train",
    [
        lambda df: df.assign(ds=df["ds"].dt.tz_convert("Europe/London")),
        lambda df: df.astype({"ds": "timestamp[us, tz=UTC][pyarrow]"}),
        lambda df: df.assign(ds=df["ds"].astype("int64")),
    ],
    ids=["other-zone", "pyarrow", "int64-ns"],
)
def test_forecast_fitted_values_h_casts_train_df_time(make_train):
    df = generate_daily_series(2, min_length=30, max_length=30)
    fit_df = df.assign(ds=df["ds"].dt.tz_localize("UTC"))
    fcst = MLForecast(models=LinearRegression(), freq="D", lags=[1])
    fcst.fit(fit_df, fitted=True, cache_train_df=False)
    expected = fcst.forecast_fitted_values(h=2, train_df=fit_df)
    got = fcst.forecast_fitted_values(h=2, train_df=make_train(fit_df))
    pd.testing.assert_frame_equal(got, expected)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_forecast_fitted_values_h_without_origins_keeps_dtypes(engine):
    df = generate_daily_series(2, min_length=30, max_length=30)
    if engine == "polars":
        df = pl.from_pandas(df)
    fcst = MLForecast(models=LinearRegression(), freq=_freq(engine), lags=[1])
    fcst.fit(df, fitted=True)
    h1 = fcst.forecast_fitted_values(h=1)
    for res in (fcst.forecast_fitted_values(h=40), fcst.forecast_fitted_values(h=2)):
        assert list(zip(res.columns, res.dtypes)) == list(zip(h1.columns, h1.dtypes))


def test_forecast_fitted_values_h_ids_seen_in_fit():
    df = generate_daily_series(2, min_length=30, max_length=30)
    short = df[df["unique_id"] == "id_1"].head(5)
    fit_df = pd.concat([df[df["unique_id"] == "id_0"], short])
    fcst = MLForecast(models=LinearRegression(), freq="D", lags=[7])
    fcst.fit(fit_df, fitted=True, cache_train_df=False)
    # a fitted series too short for one-step values gives no rows
    assert len(fcst.forecast_fitted_values(h=2, train_df=short)) == 0
    unknown = short.assign(
        unique_id=short["unique_id"].cat.rename_categories(["x", "y"])
    )
    with pytest.raises(ValueError, match="dtypes used in `fit`"):
        fcst.forecast_fitted_values(h=2, train_df=unknown)
    shifted = fit_df.assign(ds=fit_df["ds"] + pd.Timedelta(days=365))
    with pytest.raises(ValueError, match=r"from `fit`\.$"):
        fcst.forecast_fitted_values(h=2, train_df=shifted)


@pytest.mark.parametrize("subset", [False, True])
def test_forecast_fitted_values_h_keeps_fit_category_order(subset):
    df = generate_daily_series(3, min_length=30, max_length=30)
    fit_df = df.astype({"unique_id": str}).astype(
        {"unique_id": pd.CategoricalDtype(["id_2", "id_0", "id_1"])}
    )
    train = df.astype({"unique_id": str})
    if subset:
        train = train[train["unique_id"] != "id_0"]
    train = train.astype({"unique_id": "category"})
    fcst = MLForecast(models=LinearRegression(), freq="D", lags=[1])
    fcst.fit(fit_df, fitted=True, cache_train_df=False)
    expected = fcst.forecast_fitted_values(h=2, train_df=fit_df)
    if subset:
        expected = expected[expected["unique_id"] != "id_0"].reset_index(drop=True)
    got = fcst.forecast_fitted_values(h=2, train_df=train)
    assert list(got["unique_id"].cat.categories) == ["id_2", "id_0", "id_1"]
    pd.testing.assert_frame_equal(got, expected)


def test_non_feature_cols_forecast_fitted_values_with_static(aux_cols_series):
    # the per-series history there has no static columns
    statics = _statics(aux_cols_series)
    df = aux_cols_series[aux_cols_series["unique_id"].isin(["id_00", "id_01"])]
    df = df.groupby("unique_id", observed=True).tail(40)
    fcst = MLForecast(models=LinearRegression(), freq="D", lags=[1])
    fcst.fit(
        df,
        static_features=statics,
        non_feature_cols=[statics[0]],
        fitted=True,
    )
    res = fcst.forecast_fitted_values(h=2)
    assert res.shape[0] > 0


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_non_feature_cols_predict_ignores_unused_x_df_columns(aux_cols_series, engine):
    df = _with_dynamic(aux_cols_series)
    statics = _statics(aux_cols_series)
    fcst = MLForecast(models=LinearRegression(), freq="D", lags=[1])
    fcst.fit(df, static_features=statics, non_feature_cols=["promo"])
    future = _future_dynamic(fcst, 3)
    unused = future.assign(extra=np.nan, other="x")
    if engine == "polars":
        df, future, unused = map(pl.from_pandas, (df, future, unused))
        fcst = MLForecast(models=LinearRegression(), freq="1d", lags=[1])
        fcst.fit(df, static_features=statics, non_feature_cols=["promo"])
    expected = fcst.predict(3, X_df=future)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        actual = fcst.predict(3, X_df=unused)
    if engine == "polars":
        expected, actual = expected.to_pandas(), actual.to_pandas()
    pd.testing.assert_frame_equal(actual, expected)

    # nothing is required: an X_df with only unused columns is ignored
    fcst.fit(df, static_features=statics, non_feature_cols=["promo", "aux"])
    expected = fcst.predict(3)
    actual = fcst.predict(3, X_df=unused)
    if engine == "polars":
        expected, actual = expected.to_pandas(), actual.to_pandas()
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("dropna", [True, False])
def test_non_feature_cols_fit_matches_preprocess(aux_cols_series, engine, dropna):
    df = _with_dynamic(aux_cols_series).assign(
        w=lambda x: np.linspace(0.5, 1.5, x.shape[0])
    )
    if engine == "polars":
        df = pl.from_pandas(df)
    statics = _statics(aux_cols_series)
    kwargs = dict(
        static_features=statics,
        non_feature_cols=[statics[0], "promo"],
        weight_col="w",
        dropna=dropna,
    )

    def make():
        return MLForecast(
            models=HistGradientBoostingRegressor(max_iter=5),
            freq="1d" if engine == "polars" else "D",
            lags=[1, 7],
            lag_transforms={1: [RollingMean(7, bucket_by=[statics[0]])]},
            date_features=["weekday" if engine == "polars" else "dayofweek"],
        )

    fit = make().fit(df, **kwargs)
    manual = make()
    prep = manual.preprocess(df, **kwargs)
    for col in ["unique_id", "ds", "y", statics[0], "promo"]:
        assert col in prep.columns
    X, y = manual._extract_X_y(prep, "y", "w")
    manual.fit_models(X, y)
    assert fit.ts.features_order_ == manual.ts.features_order_
    assert statics[0] not in fit.ts.features_order_
    future = _future_dynamic(fit, 3)
    expected = manual.predict(3, X_df=future)
    actual = fit.predict(3, X_df=future)
    if engine == "polars":
        expected, actual = expected.to_pandas(), actual.to_pandas()
    pd.testing.assert_frame_equal(actual, expected)


def test_fit_with_intervals_leaves_no_cv_state():
    # the conformity scores come from a cross-validation that must run on a
    # copy: the instance only carries what `fit` itself sets
    df = generate_daily_series(3, min_length=30, max_length=30)
    fcst = MLForecast(models=LinearRegression(), freq="D", lags=[1, 2])
    fcst.fit(df, prediction_intervals=PredictionIntervals(n_windows=2, h=1))
    assert not hasattr(fcst, "cv_models_")
    assert not hasattr(fcst, "cv_fitted_values_")
    assert fcst._calibration_ is not None
    assert fcst.models_ is not None


def test_transfer_level_out_of_range_raises():
    df = generate_daily_series(3, min_length=30, max_length=30)
    fcst = MLForecast(models=LinearRegression(), freq="D", lags=[1, 2])
    fcst.fit(df, prediction_intervals=PredictionIntervals(n_windows=2, h=1))
    new_df = fcst.make_future_dataframe(5).assign(y=1.0)
    new_df = pd.concat([df, new_df]).sort_values(["unique_id", "ds"])
    with pytest.raises(ValueError, match="range"):
        fcst.transfer(new_df, Recalibration()).predict(1, level=[150])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_null_times_raise(engine):
    series = generate_daily_series(2, min_length=50, max_length=50)
    series_with_nulls = series.copy()
    series_with_nulls.loc[3, "ds"] = pd.NaT
    freq = "D"
    if engine == "polars":
        series = pl.from_pandas(series)
        series_with_nulls = pl.from_pandas(series_with_nulls)
        freq = "1d"
    fcst = MLForecast(models=[LinearRegression()], freq=freq, lags=[1])
    calls = [
        lambda: fcst.preprocess(series_with_nulls),
        lambda: fcst.preprocess(series_with_nulls, validate_data=False),
        lambda: fcst.fit(series_with_nulls),
        lambda: fcst.cross_validation(series_with_nulls, n_windows=2, h=2),
        lambda: fcst.ts.fit_transform(series_with_nulls, "unique_id", "ds", "y"),
        lambda: LightGBMCV(freq=freq, lags=[1]).fit(
            series_with_nulls, n_windows=2, h=2, num_iterations=1
        ),
    ]
    # utilsforecast main words this as "The time column ('ds') contains null values."
    null_ds_msg = r"(ds column|time column \('ds'\)) contains null values"
    for call in calls:
        with pytest.raises(ValueError, match=null_ds_msg):
            call()
    fcst.fit(series)
    with pytest.raises(ValueError, match=null_ds_msg):
        fcst.update(series_with_nulls)


def _without_pooled_states_df():
    return pd.DataFrame(
        {
            "unique_id": ["a"] * 4 + ["b"] * 4,
            "ds": [1, 2, 3, 4, 1, 2, 3, 4],
            "y": [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0],
        }
    )


@pytest.mark.parametrize("max_horizon", [None, 2])
def test_predict_and_update_without_pooled_states(max_horizon):
    """Models pickled before pooled transforms existed have no `_pooled_states`."""
    fcst = MLForecast(models=[LinearRegression()], freq=1, lags=[1])
    fcst.fit(_without_pooled_states_df(), horizons=max_horizon)
    expected = fcst.predict(2)
    del fcst.ts._pooled_states
    pd.testing.assert_frame_equal(fcst.predict(2), expected)
    fcst.update(pd.DataFrame({"unique_id": ["a", "b"], "ds": [5, 5], "y": [5.0, 50.0]}))
    assert fcst.predict(1)["ds"].tolist() == [6, 6]


def test_forecast_fitted_values_without_pooled_states():
    fcst = MLForecast(models=[LinearRegression()], freq=1, lags=[1])
    fcst.fit(_without_pooled_states_df(), fitted=True)
    with pytest.warns(UserWarning, match="on demand"):
        expected = fcst.forecast_fitted_values(h=2)
    del fcst.ts._pooled_states
    with pytest.warns(UserWarning, match="on demand"):
        pd.testing.assert_frame_equal(fcst.forecast_fitted_values(h=2), expected)


def test_sparse_horizons_without_one_keep_every_series():
    df = generate_daily_series(3, min_length=40, max_length=40)
    fcst = MLForecast(
        models=[LinearRegression()],
        freq="D",
        lags=[1, 2],
        target_transforms=[Differences([1])],
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*dropped completely")
        fcst.fit(df, horizons=[3, 5], fitted=True)
    assert fcst.ts._dropped_series is None
    fitted = fcst.forecast_fitted_values(h=3)
    assert fitted["unique_id"].nunique() == 3


def test_fitted_values_follow_the_models_after_preprocess():
    df = generate_daily_series(3, min_length=40, max_length=40)
    fcst = MLForecast(models=[LinearRegression()], freq="D", lags=[1])
    fcst.fit(df, horizons=3, fitted=True)
    fcst.preprocess(df)
    assert fcst.forecast_fitted_values(h=1)["h"].unique().tolist() == [1]
