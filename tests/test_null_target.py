import operator
import pickle

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.linear_model import LinearRegression

from mlforecast import MLForecast
from mlforecast.conformal_prediction import (
    ErrorScaling,
    PredictionIntervals,
    Recalibration,
    ScaleAlignment,
)
from mlforecast.core import TimeSeries
from mlforecast.lag_transforms import (
    Combine,
    ExpandingMax,
    ExpandingMean,
    ExpandingMin,
    ExpandingQuantile,
    ExpandingStd,
    ExponentiallyWeightedMean,
    Offset,
    RollingMean,
    RollingQuantile,
    RollingStd,
    SeasonalRollingMean,
)
from mlforecast.target_transforms import (
    Differences,
    LocalMinMaxScaler,
    LocalRobustScaler,
    LocalStandardScaler,
)

N = 24
DATES = pd.date_range("2020-01-01", periods=N, freq="D")
GAP_DATES = DATES[8:11]
ROLLING_NAME = "rolling_mean_lag1_window_size3_min_samples1"


def _one_series(uid="a", base=1.0, gap=True):
    df = pd.DataFrame(
        {
            "unique_id": uid,
            "ds": DATES,
            "y": base + np.arange(N, dtype=float),
            "brand": "x",
        }
    )
    if gap:
        df.loc[df["ds"].isin(GAP_DATES), "y"] = np.nan
    return df


def _two_series(gap=True):
    return pd.concat(
        [_one_series("a", 1.0, gap=gap), _one_series("b", 50.0, gap=gap)],
        ignore_index=True,
    )[["unique_id", "ds", "y"]]


@pytest.fixture
def series():
    """A series with a 3-day hole in the middle."""
    return _one_series()[["unique_id", "ds", "y"]]


@pytest.fixture
def two_series():
    """Two aligned series where only `a` has the hole."""
    return pd.concat(
        [_one_series("a", 1.0), _one_series("b", 100.0, gap=False)], ignore_index=True
    )


def _fcst(**kwargs):
    return MLForecast(models=[LinearRegression()], freq="D", **kwargs)


def _rolling_fcst(**kwargs):
    return _fcst(lags=[1], lag_transforms={1: [RollingMean(3, 1)]}, **kwargs)


@pytest.mark.parametrize("method", ["preprocess", "fit"])
def test_null_target_raises_by_default(series, method):
    with pytest.raises(
        ValueError, match="null values. Pass `allow_null_target=True` to `fit`"
    ):
        getattr(_fcst(lags=[1]), method)(series)


def test_transfer_error_points_at_fit(series):
    fcst = _fcst(lags=[1]).fit(_one_series(gap=False)[["unique_id", "ds", "y"]])
    with pytest.raises(ValueError, match="`allow_null_target=True` to `fit`"):
        fcst.transfer(series)


def test_null_rows_dropped_even_with_dropna_false(series):
    prep = _fcst(lags=[2]).preprocess(series, allow_null_target=True, dropna=False)
    assert prep["lag2"].isna().any()
    assert not prep["y"].isna().any()
    assert set(prep["ds"]) == set(series.loc[series["y"].notna(), "ds"])


@pytest.mark.parametrize(
    "tfm, pandas_stat, min_periods",
    [
        (RollingMean(3, 1, skipna=True), "mean", 1),
        (RollingStd(3, 2, skipna=True), "std", 2),
        (RollingQuantile(0.5, 3, 1, skipna=True), "median", 1),
    ],
)
def test_skipna_matches_pandas(series, tfm, pandas_stat, min_periods):
    prep = _fcst(lag_transforms={1: [tfm]}).preprocess(
        series, allow_null_target=True, dropna=False
    )
    feat_name = [c for c in prep.columns if c not in ("unique_id", "ds", "y")][0]
    roll = series["y"].rolling(3, min_periods=min_periods)
    expected = getattr(roll, pandas_stat)().shift(1)
    expected = expected[series["y"].notna()].to_numpy()
    np.testing.assert_allclose(prep[feat_name].to_numpy(), expected, rtol=1e-12)


def test_default_skipna_follows_allow_null_target(series):
    prep = _fcst(lag_transforms={1: [RollingMean(3, 1)]}).preprocess(
        series, allow_null_target=True, dropna=False
    )
    # the window is 01-10..01-12, where only 01-12 (12.0) is observed
    row = prep.loc[prep["ds"].eq(pd.Timestamp("2020-01-13")), ROLLING_NAME]
    assert row.item() == pytest.approx(12.0)
    explicit = _fcst(lag_transforms={1: [RollingMean(3, 1, skipna=True)]}).preprocess(
        series, allow_null_target=True, dropna=False
    )
    np.testing.assert_allclose(
        prep[ROLLING_NAME], explicit[ROLLING_NAME + "_skipnaTrue"], rtol=1e-12
    )


def test_explicit_skipna_false_propagates(series):
    prep = _fcst(lag_transforms={1: [RollingMean(3, 1, skipna=False)]}).preprocess(
        series, allow_null_target=True, dropna=False
    )
    tail = prep.loc[
        prep["ds"].gt(pd.Timestamp("2020-01-11")), ROLLING_NAME + "_skipnaFalse"
    ]
    assert tail.isna().all()


def test_refitting_re_resolves_skipna(series):
    fcst = _fcst(lag_transforms={1: [RollingMean(3, 1)]})
    fcst.preprocess(series, allow_null_target=True)
    tfm = next(iter(fcst.ts.transforms.values()))
    assert tfm.skipna is None and tfm._core_tfm.skipna is True
    fcst.preprocess(_one_series(gap=False)[["unique_id", "ds", "y"]])
    tfm = next(iter(fcst.ts.transforms.values()))
    assert tfm.skipna is None and tfm._core_tfm.skipna is False


def test_skipna_resolution_reaches_wrapped_transforms(series):
    fcst = _fcst(
        lag_transforms={
            1: [
                Offset(RollingMean(3, 1), 1),
                Combine(RollingMean(3, 1), RollingMean(2, 1), operator.truediv),
                SeasonalRollingMean(7, 2, 1),
                ExpandingQuantile(0.5),
            ]
        }
    )
    prep = fcst.preprocess(series, allow_null_target=True, dropna=False)
    feats = prep.drop(columns=["unique_id", "ds", "y"])
    assert feats.shape[1] == 4
    assert feats[prep["ds"].gt(pd.Timestamp("2020-01-15"))].notna().all().all()


@pytest.mark.parametrize("skipna", [None, True])
@pytest.mark.parametrize("lag", [1, 2, 3, 4])
@pytest.mark.parametrize(
    "make",
    [
        ExpandingMean,
        ExpandingStd,
        ExpandingMin,
        ExpandingMax,
        lambda **kw: ExponentiallyWeightedMean(0.5, **kw),
    ],
)
def test_recursive_features_match_training_features(series, make, lag, skipna):
    series = series.copy()
    series.loc[series.index[-3:-1], "y"] = np.nan
    tfms = {lag: [make(skipna=skipna)]}
    fcst = _fcst(lag_transforms=tfms)
    fcst.fit(series, allow_null_target=True)
    captured = []

    def capture(X):
        captured.append(X.copy())
        return X

    preds = fcst.predict(3, before_predict_callback=capture)
    full = pd.concat(
        [series, preds.rename(columns={"LinearRegression": "y"})], ignore_index=True
    )
    prep = _fcst(lag_transforms=tfms).preprocess(
        full, allow_null_target=True, dropna=False
    )
    recursive = pd.concat(captured)
    np.testing.assert_allclose(
        recursive.to_numpy(), prep.tail(3)[recursive.columns].to_numpy()
    )


def test_pooled_skips_nulls(two_series):
    fcst = _fcst(lag_transforms={1: [RollingMean(3, 1, global_=True)]})
    prep = fcst.preprocess(two_series, allow_null_target=True, dropna=False)
    # at 01-12 the window is 01-09..01-11, where only `b` is observed
    row = prep.loc[
        prep["ds"].eq(pd.Timestamp("2020-01-12")) & prep["unique_id"].eq("a"),
        "global_" + ROLLING_NAME,
    ]
    assert row.item() == pytest.approx(np.mean([108.0, 109.0, 110.0]))


@pytest.mark.parametrize("scope", [{"global_": True}, {"bucket_by": ["brand"]}])
@pytest.mark.parametrize(
    "make",
    [
        lambda **kw: RollingMean(3, 1, **kw),
        lambda **kw: RollingQuantile(0.5, 3, 1, **kw),
        lambda **kw: SeasonalRollingMean(2, 3, 1, **kw),
        lambda **kw: ExpandingMean(**kw),
        lambda **kw: ExponentiallyWeightedMean(0.5, **kw),
    ],
)
def test_pooled_skipna_is_a_no_op(two_series, scope, make):
    outputs = []
    for skipna in [None, True]:
        prep = _fcst(lag_transforms={1: [make(skipna=skipna, **scope)]}).preprocess(
            two_series,
            allow_null_target=True,
            dropna=False,
            non_feature_cols=["brand"],
        )
        outputs.append(prep.iloc[:, -1].to_numpy())
    np.testing.assert_allclose(*outputs, equal_nan=True)


POOLED_TFMS = [
    lambda **kw: RollingMean(2, 1, **kw),
    lambda **kw: RollingQuantile(0.5, 2, 1, **kw),
    lambda **kw: SeasonalRollingMean(2, 2, 1, **kw),
    lambda **kw: ExpandingMean(**kw),
    lambda **kw: ExponentiallyWeightedMean(0.5, **kw),
]


def test_pooled_explicit_skipna_false_raises_on_single_series():
    df = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2020-01-01", periods=3, freq="D"),
            "y": [5.0, np.nan, 9.0],
        }
    )
    # the per-series path propagates the missing observation
    prep = _fcst(lag_transforms={1: [RollingMean(2, 1, skipna=False)]}).preprocess(
        df, allow_null_target=True, dropna=False
    )
    assert np.isnan(prep.iloc[-1, -1])
    with pytest.raises(ValueError, match="skipna=False isn't supported"):
        RollingMean(2, min_samples=1, global_=True, skipna=False)


@pytest.mark.parametrize("scope", [{"global_": True}, {"bucket_by": ["brand"]}])
@pytest.mark.parametrize("make", POOLED_TFMS)
def test_pooled_explicit_skipna_false_raises(scope, make):
    with pytest.raises(ValueError, match="skipna=False isn't supported"):
        make(skipna=False, **scope)


@pytest.mark.parametrize("scope", [{"global_": True}, {"bucket_by": ["brand"]}])
@pytest.mark.parametrize("make", POOLED_TFMS)
def test_pooled_skipna_false_set_after_construction_raises_at_fit(
    two_series, scope, make
):
    tfm = make(**scope).set_params(skipna=False)
    fcst = _fcst(lag_transforms={1: [tfm]})
    with pytest.raises(ValueError, match="skipna=False isn't supported"):
        fcst.preprocess(
            two_series,
            allow_null_target=True,
            dropna=False,
            non_feature_cols=["brand"],
        )


@pytest.mark.parametrize(
    "skipna, scope",
    [
        (None, {}),
        (False, {}),
        (True, {}),
        (None, {"global_": True}),
        (True, {"global_": True}),
        (None, {"bucket_by": ["brand"]}),
        (True, {"bucket_by": ["brand"]}),
    ],
)
def test_rolling_quantile_passes_a_bool_skipna_to_coreforecast(skipna, scope):
    tfm = RollingQuantile(0.5, 3, 1, skipna=skipna, **scope)._set_core_tfm(1)
    assert tfm._core_tfm.skipna is (skipna is True)


@pytest.mark.parametrize(
    "tfm",
    [Differences([1]), LocalStandardScaler(skipna=False), LocalMinMaxScaler(False)],
)
def test_nan_propagating_target_transforms_rejected(series, tfm):
    with pytest.raises(ValueError, match="not supported with these target transforms"):
        _fcst(lags=[1], target_transforms=[tfm]).preprocess(
            series, allow_null_target=True
        )


@pytest.mark.parametrize(
    "make, stats",
    [
        (LocalStandardScaler, lambda y: [y.mean(), y.std(ddof=0)]),
        (LocalMinMaxScaler, lambda y: [y.min(), y.max() - y.min()]),
        (lambda: LocalRobustScaler("iqr"), None),
    ],
)
def test_default_scalers_skip_nulls_with_allow_null_target(series, make, stats):
    scaler = make()
    prep = _rolling_fcst(target_transforms=[scaler]).preprocess(
        series, allow_null_target=True
    )
    assert not prep["y"].isna().any()
    assert not np.isnan(scaler.scaler_.stats_).any()
    if stats is not None:
        np.testing.assert_allclose(
            scaler.scaler_.stats_.ravel(), stats(series["y"].dropna()), rtol=1e-10
        )


def test_scaler_skipna_re_resolves_on_each_fit(series):
    scaler = LocalStandardScaler()
    fcst = _rolling_fcst(target_transforms=[scaler])
    fcst.preprocess(series, allow_null_target=True)
    assert scaler.scaler_.skipna is True
    fcst.preprocess(_one_series(gap=False)[["unique_id", "ds", "y"]])
    assert scaler.scaler_.skipna is False


@pytest.mark.parametrize(
    "scaler",
    [LocalStandardScaler(), LocalMinMaxScaler(), LocalRobustScaler("iqr")],
)
@pytest.mark.parametrize("allow_null_target", [False, True])
def test_scalers_pickle(series, scaler, allow_null_target):
    if not allow_null_target:
        series = _one_series(gap=False)[["unique_id", "ds", "y"]]
    fcst = _rolling_fcst(target_transforms=[scaler])
    fcst.fit(series, allow_null_target=allow_null_target)
    restored = pickle.loads(pickle.dumps(fcst))
    pd.testing.assert_frame_equal(restored.predict(2), fcst.predict(2))


def test_fit_predict_and_fitted_values(series):
    fcst = _rolling_fcst()
    fcst.fit(series, fitted=True, allow_null_target=True)
    assert fcst.predict(3)["LinearRegression"].notna().all()
    fitted = fcst.forecast_fitted_values()
    assert not fitted["y"].isna().any()
    assert not set(fitted["ds"]) & set(GAP_DATES)


def test_max_horizon(series):
    fcst = _rolling_fcst()
    fcst.fit(series, max_horizon=2, allow_null_target=True)
    assert fcst.predict(2)["LinearRegression"].notna().all()


@pytest.mark.parametrize("refit", [True, False])
def test_cross_validation(series, refit):
    cv = _rolling_fcst().cross_validation(
        series, n_windows=2, h=2, refit=refit, allow_null_target=True
    )
    assert cv.shape[0] == 4
    assert cv["LinearRegression"].notna().all()


def test_cross_validation_returns_null_targets():
    df = _one_series(gap=False)[["unique_id", "ds", "y"]]
    df.loc[df["ds"].eq(DATES[-1]), "y"] = np.nan
    cv = _rolling_fcst().cross_validation(df, n_windows=2, h=2, allow_null_target=True)
    assert cv.shape[0] == 4
    assert cv["y"].isna().sum() == 1
    assert cv["LinearRegression"].notna().all()


def test_history_warmup(series):
    trained = _rolling_fcst().fit(series, allow_null_target=True)
    warmed = _rolling_fcst()
    warmed.models_ = trained.models_
    warmed.history_warmup(series, allow_null_target=True)
    pd.testing.assert_frame_equal(warmed.predict(2), trained.predict(2))


def test_transfer_inherits_the_flag(series):
    fcst = _rolling_fcst().fit(series, allow_null_target=True)
    pd.testing.assert_frame_equal(fcst.transfer(series).predict(2), fcst.predict(2))


def test_recursive_multistep_fitted_values_with_leading_nulls():
    df = _one_series(gap=False)[["unique_id", "ds", "y"]]
    df.loc[df["ds"].isin(DATES[:2]), "y"] = np.nan
    fcst = _rolling_fcst()
    fcst.fit(df, fitted=True, allow_null_target=True)
    fitted = fcst.forecast_fitted_values(h=2)
    assert fitted.shape[0] > 0
    assert not fitted["y"].isna().any()


def test_polars_parity(series):
    kwargs = dict(allow_null_target=True, dropna=False)
    tfms = {1: [RollingMean(3, 1)]}
    pd_prep = MLForecast(
        models=[LinearRegression()], freq="D", lags=[1], lag_transforms=tfms
    ).preprocess(series, **kwargs)
    pl_prep = MLForecast(
        models=[LinearRegression()], freq="1d", lags=[1], lag_transforms=tfms
    ).preprocess(pl.from_pandas(series), **kwargs)
    np.testing.assert_allclose(
        pd_prep.drop(columns=["unique_id", "ds"]).to_numpy(),
        pl_prep.drop(["unique_id", "ds"]).to_numpy(),
        rtol=1e-12,
    )


def test_timeseries_api(series):
    ts = TimeSeries(freq="D", lags=[1], lag_transforms={1: [RollingMean(3, 1)]})
    out = ts.fit_transform(
        series,
        id_col="unique_id",
        time_col="ds",
        target_col="y",
        allow_null_target=True,
    )
    assert not out["y"].isna().any()


def test_lightgbm_cv():
    pytest.importorskip("lightgbm")
    from mlforecast.lgb_cv import LightGBMCV

    cv = LightGBMCV(freq="D", lags=[1], lag_transforms={1: [RollingMean(3, 1)]})
    hist = cv.fit(
        _two_series(),
        n_windows=2,
        h=2,
        num_iterations=2,
        eval_every=2,
        params={"verbosity": -1},
        allow_null_target=True,
    )
    assert np.isfinite(hist[-1][1])


def test_trailing_null_does_not_drop_the_series():
    df = _one_series(gap=False)[["unique_id", "ds", "y"]]
    df.loc[df["ds"].eq(DATES[-1]), "y"] = np.nan
    fcst = _rolling_fcst(target_transforms=[LocalStandardScaler()])
    fcst.fit(df, fitted=True, allow_null_target=True)
    assert fcst.ts._dropped_series is None
    fitted = fcst.forecast_fitted_values()
    assert fitted.shape[0] > 0
    assert not fitted["y"].isna().any()


def test_fully_null_series_is_dropped():
    df = _two_series(gap=False)
    df.loc[df["unique_id"].eq("b"), "y"] = np.nan
    fcst = _rolling_fcst()
    with pytest.warns(UserWarning, match="dropped completely"):
        fcst.preprocess(df, allow_null_target=True)
    assert list(fcst.ts.uids[fcst.ts._dropped_series]) == ["b"]


class _CountingRegression(LinearRegression):
    n_fits = 0

    def fit(self, X, y, **kwargs):
        type(self).n_fits += 1
        return super().fit(X, y, **kwargs)


def test_prediction_intervals_with_observed_tail():
    fcst = _rolling_fcst()
    fcst.fit(
        _two_series(),
        allow_null_target=True,
        prediction_intervals=PredictionIntervals(n_windows=2, h=2),
    )
    preds = fcst.predict(2, level=[80])
    assert (
        preds[["LinearRegression-lo-80", "LinearRegression-hi-80"]].notna().all().all()
    )


def test_null_calibration_target_raises_before_training():
    df = _one_series(gap=False)[["unique_id", "ds", "y"]]
    df.loc[df["ds"].eq(DATES[-4]), "y"] = np.nan
    _CountingRegression.n_fits = 0
    fcst = MLForecast(
        models=[_CountingRegression()],
        freq="D",
        lags=[1],
        lag_transforms={1: [RollingMean(3, 1)]},
    )
    with pytest.raises(ValueError, match="needs the last 4 values of each serie"):
        fcst.fit(
            df,
            allow_null_target=True,
            prediction_intervals=PredictionIntervals(n_windows=2, h=2),
        )
    assert _CountingRegression.n_fits == 0


def _fitted_with_intervals():
    fcst = _rolling_fcst()
    return fcst.fit(
        _two_series(gap=False),
        allow_null_target=True,
        prediction_intervals=PredictionIntervals(n_windows=2, h=2),
    )


@pytest.mark.parametrize(
    "method",
    [Recalibration(), Recalibration(step_size=2), ErrorScaling()],
)
def test_transfer_rejects_null_calibration_target(method, monkeypatch):
    fcst = _fitted_with_intervals()
    new_df = _two_series(gap=False).replace({"unique_id": {"a": "c", "b": "d"}})
    new_df.loc[new_df["ds"].eq(DATES[-2]), "y"] = np.nan

    def no_backtest(*_args, **_kwargs):
        raise AssertionError("the backtest ran")

    monkeypatch.setattr("mlforecast.forecast._frozen_backtest", no_backtest)
    with pytest.raises(ValueError, match="calibration needs the last"):
        fcst.transfer(new_df, method)


@pytest.mark.parametrize("method", [Recalibration(), ErrorScaling(), ScaleAlignment()])
def test_transfer_with_observed_tail(method):
    fcst = _fitted_with_intervals()
    new_df = _two_series().replace({"unique_id": {"a": "c", "b": "d"}})
    preds = fcst.transfer(new_df, method).predict(2, level=[80])
    assert (
        preds[["LinearRegression-lo-80", "LinearRegression-hi-80"]].notna().all().all()
    )
