import operator
from typing import Any
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from mlforecast import MLForecast
from mlforecast.core import TimeSeries
from mlforecast.lag_transforms import (
    Combine,
    ExpandingMax,
    ExpandingMean,
    ExpandingMin,
    ExpandingQuantile,
    ExpandingStd,
    ExponentiallyWeightedMean,
    LookupLag,
    Offset,
    RollingMax,
    RollingMean,
    RollingMin,
    RollingQuantile,
    RollingStd,
    SeasonalRollingMean,
    SeasonalRollingQuantile,
)
from mlforecast.pooled import EwmK
from mlforecast.target_transforms import Differences, GlobalSklearnTransformer


def _panel(engine="pandas", n_series=4, n_times=12, seed=0):
    rng = np.random.default_rng(seed)
    data = {
        "unique_id": np.repeat([f"s{i}" for i in range(n_series)], n_times),
        "ds": np.tile(np.arange(n_times), n_series),
        "y": rng.normal(10, 1, n_series * n_times),
        "brand": np.repeat(np.arange(n_series) % 2, n_times),
        "promo": rng.integers(0, 2, n_series * n_times),
    }
    if engine == "polars":
        return pl.DataFrame(data)
    return pd.DataFrame(data)


def _future(df, h, seed=1):
    rng = np.random.default_rng(seed)
    ids = np.repeat(sorted(df["unique_id"].unique()), h)
    last = df["ds"].max()
    return pd.DataFrame(
        {
            "unique_id": ids,
            "ds": np.tile(np.arange(last + 1, last + 1 + h), len(ids) // h),
            "promo": rng.integers(0, 2, len(ids)),
        }
    )


def _fit_ts(df, tfms, **kwargs):
    ts = TimeSeries(freq=1, lag_transforms={1: tfms})
    res = ts.fit_transform(
        df, id_col="unique_id", time_col="ds", target_col="y", dropna=False, **kwargs
    )
    return ts, res


@pytest.mark.parametrize("kwarg", ["groupby", "global", "partition_by"])
def test_removed_scope_kwargs_raise(kwarg):
    with pytest.raises(TypeError, match=kwarg):
        RollingMean(3, **{kwarg: ["brand"]})


@pytest.mark.parametrize("kwarg", ["groupby", "partition_by"])
def test_lookup_lag_removed_kwargs_raise(kwarg):
    with pytest.raises(TypeError, match=kwarg):
        LookupLag(**{kwarg: ["unique_id", "brand"]})


def test_global_and_bucket_by_exclusive():
    with pytest.raises(ValueError, match="can't be used together"):
        RollingMean(3, global_=True, bucket_by=["brand"])


@pytest.mark.parametrize(
    "make_tfm",
    [
        lambda bucket_by: RollingMean(3, bucket_by=bucket_by),
        lambda bucket_by: ExpandingMean(bucket_by=bucket_by),
        lambda bucket_by: ExponentiallyWeightedMean(0.5, bucket_by=bucket_by),
    ],
)
@pytest.mark.parametrize("bucket_by", [[], ()])
def test_empty_bucket_by_raises(make_tfm, bucket_by):
    with pytest.raises(ValueError, match="use `global_=True`"):
        make_tfm(bucket_by)


def test_time_agg_requires_pooled_scope():
    with pytest.raises(ValueError, match="pooled scope"):
        RollingMean(3, time_agg="sum")
    # EWM's default time_agg is allowed per series
    ExponentiallyWeightedMean(0.5)


@pytest.mark.parametrize(
    "tfm, name",
    [
        (RollingMean(3, global_=True), "global_rolling_mean_lag1_window_size3"),
        (
            RollingMean(3, bucket_by=["brand"]),
            "bucketby_brand_rolling_mean_lag1_window_size3",
        ),
        (
            RollingMean(3, bucket_by=["unique_id", "promo"]),
            "bucketby_unique_id__promo_rolling_mean_lag1_window_size3",
        ),
        (
            RollingMean(3, bucket_by=["promo", "unique_id"]),
            "bucketby_promo__unique_id_rolling_mean_lag1_window_size3",
        ),
        (
            LookupLag(bucket_by=["unique_id", "promo"]),
            "bucketby_unique_id__promo_lookup_lag1",
        ),
    ],
)
def test_feature_names(tfm, name):
    assert tfm._get_name(1) == name


@pytest.mark.parametrize(
    "tfm, match",
    [
        (
            RollingMean(3, bucket_by=["unique_id"]),
            "with min_samples=1 and without bucket_by instead",
        ),
        (
            RollingMean(3, bucket_by=["unique_id", "brand"]),
            "with min_samples=1 and without bucket_by instead",
        ),
        (
            RollingMean(3, min_samples=2, bucket_by=["unique_id", "brand"]),
            "use the transform without bucket_by instead",
        ),
        (
            ExpandingMean(bucket_by=["unique_id", "brand"]),
            "use the transform without bucket_by instead",
        ),
        (LookupLag(bucket_by=["promo"]), "LookupLag's bucket_by must include"),
        (LookupLag(bucket_by=["unique_id"]), "use `Lag` instead"),
        (
            RollingMean(3, bucket_by=["unique_id", "promo"], time_agg="sum"),
            "time_agg requires a bucket_by without",
        ),
        (
            Offset(RollingMean(3, bucket_by=["unique_id"]), 1),
            "only static",
        ),
    ],
)
def test_fit_rejects_keys(tfm, match):
    with pytest.raises(ValueError, match=match):
        _fit_ts(_panel(), [tfm], static_features=["brand"])


def test_id_and_dynamic_key_allowed():
    # brand isn't listed, so the key is dynamic and re-bucketed every step
    _fit_ts(_panel(), [RollingMean(3, bucket_by=["unique_id", "brand"])])
    _fit_ts(
        _panel(),
        [ExponentiallyWeightedMean(0.5, bucket_by=["unique_id", "promo"])],
    )


def test_combine_needs_same_key():
    pooled = RollingMean(3, bucket_by=["brand"])
    with pytest.raises(ValueError, match="different global_/bucket_by"):
        Combine(pooled, RollingMean(3), operator.truediv)
    with pytest.raises(ValueError, match="different global_/bucket_by"):
        Combine(pooled, RollingMean(3, global_=True), operator.truediv)
    # same key in a different order
    Combine(
        RollingMean(3, bucket_by=["brand", "promo"]),
        RollingMean(5, bucket_by=["promo", "brand"]),
        operator.truediv,
    )


def test_key_order_shares_state():
    df = _panel()
    with pytest.warns(UserWarning, match="only differ in column order") as record:
        ts, res = _fit_ts(
            df,
            [
                RollingMean(3, bucket_by=["promo", "unique_id"]),
                RollingMean(3, bucket_by=["unique_id", "promo"]),
                LookupLag(bucket_by=["unique_id", "promo"]),
            ],
        )
    assert sum("column order" in str(w.message) for w in record) == 1
    assert list(ts._pooled_states) == [("promo", "unique_id")]
    np.testing.assert_allclose(
        res["bucketby_promo__unique_id_rolling_mean_lag1_window_size3"],
        res["bucketby_unique_id__promo_rolling_mean_lag1_window_size3"],
    )


def test_min_samples_default_with_id_in_key():
    ts, _ = _fit_ts(
        _panel(),
        [
            RollingMean(3, bucket_by=["unique_id", "promo"]),
            RollingMean(3, bucket_by=["promo"]),
        ],
    )
    kernels = {
        key: leaves[0]._pooled_kernel for key, leaves in ts._get_pooled_tfms().items()
    }
    assert kernels[("promo", "unique_id")].min_samples() == 1
    assert kernels[("promo",)].min_samples() == 3


@pytest.mark.parametrize("static", [True, False])
def test_ewm_warning_only_with_dynamic_key(static):
    kwargs = {"static_features": ["brand"]} if static else {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tfm = ExponentiallyWeightedMean(0.5, bucket_by=["brand"])
        _fit_ts(_panel(), [tfm], **kwargs)
    msgs = [str(w.message) for w in caught if "Partitioned EWM" in str(w.message)]
    assert bool(msgs) is not static


def test_dynamic_key_requires_x_df_and_updates():
    df = _panel()
    fcst = MLForecast(
        models=[LinearRegression()],
        freq=1,
        lags=[1],
        lag_transforms={1: [ExpandingMean(bucket_by=["promo"])]},
    )
    fcst.fit(df.drop(columns="brand"))
    with pytest.raises(ValueError, match="X_df is required.*promo"):
        fcst.predict(2)
    new = _future(df, 2).assign(y=1.0)
    with pytest.raises(ValueError, match=r"\['promo'\] must be provided"):
        fcst.update(new.drop(columns="promo"))
    fcst.update(new)
    preds = fcst.predict(2, X_df=_future(pd.concat([df, new]), 2, seed=2))
    assert preds.shape[0] == 8


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_predict_ids_with_id_in_key(engine):
    df = _panel(engine)
    fcst = MLForecast(
        models=[HistGradientBoostingRegressor(max_iter=5)],
        freq=1,
        lags=[1],
        lag_transforms={
            1: [
                RollingMean(3, min_samples=1, bucket_by=["unique_id", "promo"]),
                LookupLag(bucket_by=["unique_id", "promo"]),
            ]
        },
    )
    fcst.fit(df, static_features=["brand"], dropna=False)
    X_df = _future(df.to_pandas() if engine == "polars" else df, 3)
    if engine == "polars":
        X_df = pl.from_pandas(X_df)
    full = fcst.predict(3, X_df=X_df)
    sub = fcst.predict(3, X_df=X_df, ids=["s1", "s3"])
    if engine == "polars":
        full, sub = full.to_pandas(), sub.to_pandas()
    expected = full[full["unique_id"].isin(["s1", "s3"])].reset_index(drop=True)
    pd.testing.assert_frame_equal(sub, expected)


def test_predict_ids_rejected_when_pooling_across_series():
    df = _panel()
    fcst = MLForecast(
        models=[LinearRegression()],
        freq=1,
        lags=[1],
        lag_transforms={1: [RollingMean(3, bucket_by=["brand"])]},
    )
    fcst.fit(df.drop(columns="promo"), static_features=["brand"])
    with pytest.raises(ValueError, match="Cannot use `ids`"):
        fcst.predict(2, ids=["s1"])


def _to_pandas(df: pd.DataFrame | pl.DataFrame) -> pd.DataFrame:
    return df.to_pandas() if isinstance(df, pl.DataFrame) else df


def _to_engine(df: pd.DataFrame, engine: str) -> pd.DataFrame | pl.DataFrame:
    return pl.from_pandas(df) if engine == "polars" else df


def _assert_subset_matches_full(
    sub: pd.DataFrame | pl.DataFrame,
    full: pd.DataFrame | pl.DataFrame,
    ids: list[Any],
) -> None:
    sub_pd = _to_pandas(sub)
    full_pd = _to_pandas(full)
    expected = full_pd[full_pd["unique_id"].isin(ids)].reset_index(drop=True)
    pd.testing.assert_frame_equal(sub_pd, expected)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("keep_last_n", [None, 5])
def test_predict_ids_complete_static_group_matches_full(
    engine: str, keep_last_n: int | None
) -> None:
    # Arrange
    rng = np.random.default_rng(7)
    n_times = 14
    # Three brands: 0 = {s0, s3}, 1 = {s1, s2}, 2 = {s4} (singleton).
    series_brands = [("s0", 0), ("s1", 1), ("s2", 1), ("s3", 0), ("s4", 2)]
    rows = []
    for sid, br in series_brands:
        for t in range(n_times):
            rows.append((sid, t, float(rng.normal(10 + 3 * br, 1.5)), br))
    df = pd.DataFrame(rows, columns=["unique_id", "ds", "y", "brand"])
    df_engine = _to_engine(df, engine)

    fcst = MLForecast(
        models=[LinearRegression(), LinearRegression(fit_intercept=False)],
        freq=1,
        lags=[1],
        lag_transforms={
            1: [
                RollingMean(3, min_samples=1, bucket_by=["brand"]),
                RollingStd(3, min_samples=2, bucket_by=["brand"]),
                RollingMin(3, min_samples=1, bucket_by=["brand"]),
                RollingMax(3, min_samples=1, bucket_by=["brand"]),
                RollingQuantile(0.5, 3, min_samples=1, bucket_by=["brand"]),
                SeasonalRollingMean(2, 2, min_samples=1, bucket_by=["brand"]),
                SeasonalRollingQuantile(0.5, 2, 2, min_samples=1, bucket_by=["brand"]),
                ExpandingMean(bucket_by=["brand"]),
                ExpandingStd(bucket_by=["brand"]),
                ExpandingMin(bucket_by=["brand"]),
                ExpandingMax(bucket_by=["brand"]),
                ExpandingQuantile(0.5, bucket_by=["brand"]),
                ExponentiallyWeightedMean(0.5, bucket_by=["brand"]),
                RollingMean(3, min_samples=1, bucket_by=["brand"], time_agg="mean"),
                Offset(RollingMean(2, min_samples=1, bucket_by=["brand"]), 1),
                Combine(
                    RollingMean(2, min_samples=1, bucket_by=["brand"]),
                    RollingMean(4, min_samples=1, bucket_by=["brand"]),
                    operator.sub,
                ),
            ]
        },
    )
    fcst.fit(df_engine, static_features=["brand"], keep_last_n=keep_last_n)
    full = fcst.predict(4)

    # Verify PooledState compacts during subset prediction and restores after.
    seen_n_buckets: list[int] = []

    def _record_buckets(x: Any) -> Any:
        seen_n_buckets.append(fcst.ts._pooled_states[("brand",)].n_buckets)
        return x

    # Act
    sub_single = fcst.predict(
        4, ids=["s0", "s3"], before_predict_callback=_record_buckets
    )

    # Assert
    _assert_subset_matches_full(sub=sub_single, full=full, ids=["s0", "s3"])
    assert seen_n_buckets and all(n == 1 for n in seen_n_buckets)
    assert fcst.ts._pooled_states[("brand",)].n_buckets == 3

    for subset in (["s4"], ["s4", "s2", "s1"]):
        sub = fcst.predict(4, ids=subset)
        _assert_subset_matches_full(sub=sub, full=full, ids=subset)

    # Full prediction after subset calls must stay identical (state restored).
    pd.testing.assert_frame_equal(_to_pandas(fcst.predict(4)), _to_pandas(full))


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_predict_ids_row_only_state(engine: str) -> None:
    # Arrange
    df = _panel(engine, n_series=4, n_times=12, seed=11)
    df = df.drop("promo") if engine == "polars" else df.drop(columns="promo")
    fcst = MLForecast(
        models=[LinearRegression()],
        freq=1,
        lags=[1],
        lag_transforms={
            1: [
                RollingQuantile(0.5, 3, min_samples=1, bucket_by=["brand"]),
                ExpandingQuantile(0.25, bucket_by=["brand"]),
            ]
        },
    )
    fcst.fit(df, static_features=["brand"])
    assert all(not s.base for s in fcst.ts._pooled_states.values())

    # Act
    full = fcst.predict(3)
    sub = fcst.predict(3, ids=["s0", "s2"])

    # Assert
    _assert_subset_matches_full(sub=sub, full=full, ids=["s0", "s2"])


def test_predict_ids_trimmed_empty_row_store_bucket() -> None:
    # Arrange
    rng = np.random.default_rng(13)
    n_times = 12
    # brand 0 only sees promo=1 at t=0, so keep_last_n=5 trims all rows from
    # bucket (brand=0, promo=1) before subset prediction requests it.
    rows = []
    for sid, br in [("s0", 0), ("s1", 1), ("s2", 0), ("s3", 1)]:
        for t in range(n_times):
            promo = 1 if (br == 0 and t == 0) else 0
            rows.append((sid, t, float(rng.normal(10 + br, 1.0)), br, promo))
    df = pd.DataFrame(rows, columns=["unique_id", "ds", "y", "brand", "promo"])
    fcst = MLForecast(
        models=[HistGradientBoostingRegressor(max_iter=5, random_state=0)],
        freq=1,
        lags=[1],
        lag_transforms={
            1: [RollingQuantile(0.5, 3, min_samples=1, bucket_by=["brand", "promo"])]
        },
    )
    fcst.fit(df, static_features=["brand"], keep_last_n=5, dropna=False)
    X_df = pd.DataFrame(
        [
            (sid, step, 1 if sid in ("s0", "s2") else 0)
            for sid in ["s0", "s1", "s2", "s3"]
            for step in range(n_times, n_times + 2)
        ],
        columns=["unique_id", "ds", "promo"],
    )

    # Act
    full = fcst.predict(2, X_df=X_df)
    sub = fcst.predict(2, X_df=X_df, ids=["s0", "s2"])

    # Assert
    _assert_subset_matches_full(sub=sub, full=full, ids=["s0", "s2"])


def test_ewm_kernel_take_buckets_noop_before_priming() -> None:
    # Arrange
    tfm = ExponentiallyWeightedMean(0.5, bucket_by=["brand"])
    tfm._set_core_tfm(1)
    kernel = EwmK(tfm)
    inner = kernel.make_inner()

    # Act
    kernel.take_buckets(inner=inner, bucket_idxs=np.array([0], dtype=np.int64))

    # Assert
    assert inner["_state"]["s"] is None
    assert inner["_state"]["started"] is None


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_predict_ids_mixed_static_dynamic_key(engine: str) -> None:
    # Arrange
    rng = np.random.default_rng(19)
    n_times = 12
    # brand 0 = {s0, s2}, brand 1 = {s1, s3}.
    # End training with promo=0 for brand 0, then request promo=1 in X_df so
    # historical (brand=0, promo=1) buckets not active at the last train step
    # must still be preserved by subsetting.
    rows = []
    for sid, br in [("s0", 0), ("s1", 1), ("s2", 0), ("s3", 1)]:
        for t in range(n_times):
            promo = 0 if (br == 0 and t == n_times - 1) else int((t + br) % 2)
            rows.append((sid, t, float(rng.normal(10 + br + promo, 1.0)), br, promo))
    df_pd = pd.DataFrame(rows, columns=["unique_id", "ds", "y", "brand", "promo"])
    df = _to_engine(df_pd, engine)

    fcst = MLForecast(
        models=[HistGradientBoostingRegressor(max_iter=5, random_state=0)],
        freq=1,
        lags=[1],
        lag_transforms={
            1: [
                RollingMean(3, min_samples=1, bucket_by=["brand", "promo"]),
                ExpandingMean(bucket_by=["brand", "promo"]),
                ExponentiallyWeightedMean(0.5, bucket_by=["brand", "promo"]),
                RollingQuantile(0.5, 3, min_samples=1, bucket_by=["brand", "promo"]),
                LookupLag(bucket_by=["unique_id", "promo"]),
            ]
        },
    )
    fcst.fit(df, static_features=["brand"], dropna=False)

    # Future X_df with seen promo=1 (inactive at last train step for brand 0)
    # and unseen promo=99.
    fut_rows = []
    for sid in ["s0", "s1", "s2", "s3"]:
        for step, promo in enumerate([1, 99, 0], start=n_times):
            fut_rows.append((sid, step, promo))
    X_mixed = _to_engine(
        pd.DataFrame(fut_rows, columns=["unique_id", "ds", "promo"]), engine
    )

    # Act & Assert
    full = fcst.predict(3, X_df=X_mixed)
    sub = fcst.predict(3, X_df=X_mixed, ids=["s0", "s2"])
    _assert_subset_matches_full(sub=sub, full=full, ids=["s0", "s2"])

    # All-unseen future bucket values for selected group while unselected group
    # still has seen buckets (kept_buckets fallback + empty bincount path).
    fut_unseen = _to_engine(
        pd.DataFrame(
            [
                (sid, step, 99 if sid in ("s0", "s2") else 0)
                for sid in ["s0", "s1", "s2", "s3"]
                for step in range(n_times, n_times + 2)
            ],
            columns=["unique_id", "ds", "promo"],
        ),
        engine,
    )
    full_unseen = fcst.predict(2, X_df=fut_unseen)
    sub_unseen = fcst.predict(2, X_df=fut_unseen, ids=["s0", "s2"])
    _assert_subset_matches_full(sub=sub_unseen, full=full_unseen, ids=["s0", "s2"])

    # Partial static group fails naming the missing sibling.
    with pytest.raises(ValueError, match=r"Cannot use `ids`.*brand.*s2"):
        fcst.predict(3, X_df=X_mixed, ids=["s0"])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_predict_ids_rejects_partial_subset_for_global_key(engine: str) -> None:
    # Arrange
    df_pd = _panel("pandas", n_series=4, n_times=10, seed=3).drop(columns="promo")
    df = _to_engine(df_pd, engine)
    fcst = MLForecast(
        models=[LinearRegression()],
        freq=1,
        lags=[1],
        lag_transforms={1: [RollingMean(3, global_=True)]},
    )
    fcst.fit(df, static_features=["brand"])

    # Act & Assert
    with pytest.raises(ValueError, match=r"Cannot use `ids`.*global_=True"):
        fcst.predict(2, ids=["s0", "s2"])
    full = fcst.predict(2)
    all_ids = fcst.predict(2, ids=["s3", "s1", "s2", "s0"])
    pd.testing.assert_frame_equal(_to_pandas(all_ids), _to_pandas(full))


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_predict_ids_rejects_partial_subset_for_dynamic_keys(engine: str) -> None:
    # Arrange
    df_pd = _panel("pandas", n_series=4, n_times=10, seed=3)
    df = _to_engine(df_pd, engine)
    X_df = _to_engine(_future(df_pd, 2, seed=4), engine)

    # Pure dynamic cross-series key rejects partial ids and accepts all ids.
    fcst_dyn = MLForecast(
        models=[LinearRegression()],
        freq=1,
        lags=[1],
        lag_transforms={1: [RollingMean(3, bucket_by=["promo"])]},
    )
    fcst_dyn.fit(df, static_features=["brand"])

    # Act & Assert
    with pytest.raises(ValueError, match=r"Cannot use `ids`.*dynamic.*promo"):
        fcst_dyn.predict(2, X_df=X_df, ids=["s0", "s2"])
    full_d = fcst_dyn.predict(2, X_df=X_df)
    all_d = fcst_dyn.predict(2, X_df=X_df, ids=["s0", "s1", "s2", "s3"])
    pd.testing.assert_frame_equal(_to_pandas(all_d), _to_pandas(full_d))

    # A static-looking column omitted from static_features is dynamic and
    # rejected for partial subsets.
    fcst_unmarked = MLForecast(
        models=[LinearRegression()],
        freq=1,
        lags=[1],
        lag_transforms={1: [RollingMean(3, bucket_by=["brand"])]},
    )
    fcst_unmarked.fit(df, static_features=[])
    X_brand = _to_engine(
        pd.DataFrame(
            [
                (sid, t, i % 2)
                for i, sid in enumerate(["s0", "s1", "s2", "s3"])
                for t in range(10, 12)
            ],
            columns=["unique_id", "ds", "brand"],
        ),
        engine,
    )
    with pytest.raises(ValueError, match=r"Cannot use `ids`.*dynamic.*brand"):
        fcst_unmarked.predict(2, X_df=X_brand, ids=["s0", "s2"])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_predict_ids_groups_null_static_key_values_together(engine: str) -> None:
    # Arrange
    null_pd = _panel("pandas", n_series=4, n_times=10, seed=3).drop(columns="promo")
    null_pd["brand"] = null_pd["brand"].map({0: None, 1: "B"})
    null_df = _to_engine(null_pd, engine)
    fcst = MLForecast(
        models=[LinearRegression()],
        freq=1,
        lags=[1],
        lag_transforms={1: [RollingMean(3, min_samples=1, bucket_by=["brand"])]},
    )
    fcst.fit(null_df, static_features=["brand"], non_feature_cols=["brand"])

    # Act & Assert
    with pytest.raises(ValueError, match=r"Cannot use `ids`.*brand.*s2"):
        fcst.predict(2, ids=["s0"])
    full = fcst.predict(2)
    sub = fcst.predict(2, ids=["s0", "s2"])
    _assert_subset_matches_full(sub=sub, full=full, ids=["s0", "s2"])


def test_predict_ids_multiple_bucket_by_closure() -> None:
    # Arrange
    rng = np.random.default_rng(23)
    n_times = 12

    # 1. Nested hierarchy: store_id inside region.
    # region N: store 1={s0, s1}, store 2={s2, s3}; region S: store 3={s4, s5}.
    meta = [
        ("s0", 1, "N"),
        ("s1", 1, "N"),
        ("s2", 2, "N"),
        ("s3", 2, "N"),
        ("s4", 3, "S"),
        ("s5", 3, "S"),
    ]
    df_hier = pd.DataFrame(
        [
            (sid, t, float(rng.normal(10 + st, 1.0)), st, reg)
            for sid, st, reg in meta
            for t in range(n_times)
        ],
        columns=["unique_id", "ds", "y", "store_id", "region"],
    )
    fcst_hier = MLForecast(
        models=[LinearRegression()],
        freq=1,
        lags=[1],
        lag_transforms={
            1: [
                RollingMean(3, min_samples=1, bucket_by=["store_id"]),
                RollingMean(3, min_samples=1, bucket_by=["region"]),
            ]
        },
    )
    fcst_hier.fit(
        df_hier,
        static_features=["store_id", "region"],
        non_feature_cols=["region"],
    )

    # Act & Assert: complete store_id=1 splits region="N".
    with pytest.raises(ValueError, match=r"Cannot use `ids`.*region.*s2"):
        fcst_hier.predict(3, ids=["s0", "s1"])
    full_hier = fcst_hier.predict(3)
    _assert_subset_matches_full(
        sub=fcst_hier.predict(3, ids=["s0", "s1", "s2", "s3"]),
        full=full_hier,
        ids=["s0", "s1", "s2", "s3"],
    )
    _assert_subset_matches_full(
        sub=fcst_hier.predict(3, ids=["s4", "s5"]),
        full=full_hier,
        ids=["s4", "s5"],
    )

    # 2. Cross-cutting (non-nested) groups: store_id and brand.
    # s0(1,A), s1(1,B), s2(2,B), s3(3,C) -> components {s0,s1,s2} and {s3}.
    cross_meta = [
        ("s0", 1, "A"),
        ("s1", 1, "B"),
        ("s2", 2, "B"),
        ("s3", 3, "C"),
    ]
    df_cross = pd.DataFrame(
        [
            (sid, t, float(rng.normal(10 + st, 1.0)), st, br)
            for sid, st, br in cross_meta
            for t in range(n_times)
        ],
        columns=["unique_id", "ds", "y", "store_id", "brand"],
    )
    fcst_cross = MLForecast(
        models=[LinearRegression()],
        freq=1,
        lags=[1],
        lag_transforms={
            1: [
                RollingMean(3, min_samples=1, bucket_by=["store_id"]),
                ExpandingMean(bucket_by=["brand"]),
            ]
        },
    )
    fcst_cross.fit(
        df_cross,
        static_features=["store_id", "brand"],
        non_feature_cols=["brand"],
    )
    with pytest.raises(ValueError, match=r"Cannot use `ids`.*brand.*s2"):
        fcst_cross.predict(3, ids=["s0", "s1"])
    with pytest.raises(ValueError, match=r"Cannot use `ids`.*store_id.*s0"):
        fcst_cross.predict(3, ids=["s1", "s2"])
    full_cross = fcst_cross.predict(3)
    _assert_subset_matches_full(
        sub=fcst_cross.predict(3, ids=["s0", "s1", "s2"]),
        full=full_cross,
        ids=["s0", "s1", "s2"],
    )
    _assert_subset_matches_full(
        sub=fcst_cross.predict(3, ids=["s3"]),
        full=full_cross,
        ids=["s3"],
    )

    # 3. Grouped + global_=True rejects partial ids even for a complete group.
    fcst_mixed_global = MLForecast(
        models=[LinearRegression()],
        freq=1,
        lags=[1],
        lag_transforms={
            1: [
                RollingMean(3, min_samples=1, bucket_by=["brand"]),
                RollingMean(3, min_samples=1, global_=True),
            ]
        },
    )
    fcst_mixed_global.fit(
        df_cross,
        static_features=["store_id", "brand"],
        non_feature_cols=["brand"],
    )
    with pytest.raises(ValueError, match=r"Cannot use `ids`.*global_=True"):
        fcst_mixed_global.predict(2, ids=["s3"])
    pd.testing.assert_frame_equal(
        fcst_mixed_global.predict(2, ids=["s0", "s1", "s2", "s3"]),
        fcst_mixed_global.predict(2),
    )

    # 4. Grouped + dynamic-only rejects partial ids; grouped + id-keyed allows
    # a complete static group.
    df_p = _panel("pandas", n_series=4, n_times=12, seed=5)
    X_p = _future(df_p, 3, seed=6)
    fcst_grp_dyn = MLForecast(
        models=[LinearRegression()],
        freq=1,
        lags=[1],
        lag_transforms={
            1: [
                RollingMean(3, min_samples=1, bucket_by=["brand"]),
                RollingMean(3, min_samples=1, bucket_by=["promo"]),
            ]
        },
    )
    fcst_grp_dyn.fit(df_p, static_features=["brand"])
    with pytest.raises(ValueError, match=r"Cannot use `ids`.*dynamic.*promo"):
        fcst_grp_dyn.predict(3, X_df=X_p, ids=["s0", "s2"])

    fcst_grp_id = MLForecast(
        models=[HistGradientBoostingRegressor(max_iter=5, random_state=0)],
        freq=1,
        lags=[1],
        lag_transforms={
            1: [
                RollingMean(3, min_samples=1, bucket_by=["brand"]),
                RollingMean(3, min_samples=1, bucket_by=["unique_id", "promo"]),
            ]
        },
    )
    fcst_grp_id.fit(df_p, static_features=["brand"], dropna=False)
    full_gi = fcst_grp_id.predict(3, X_df=X_p)
    _assert_subset_matches_full(
        sub=fcst_grp_id.predict(3, X_df=X_p, ids=["s0", "s2"]),
        full=full_gi,
        ids=["s0", "s2"],
    )
    with pytest.raises(ValueError, match=r"Cannot use `ids`.*brand.*s2"):
        fcst_grp_id.predict(3, X_df=X_p, ids=["s0"])


@pytest.mark.parametrize("fit_kwargs", [{"max_horizon": 3}, {"horizons": [1, 3]}])
def test_predict_ids_direct_multi_horizon(fit_kwargs: dict[str, Any]) -> None:
    # Arrange
    df = _panel("pandas", n_series=4, n_times=16, seed=31)
    X_df = _future(df, 3, seed=32)
    fcst = MLForecast(
        models=[LinearRegression()],
        freq=1,
        lags=[1],
        lag_transforms={
            1: [
                RollingMean(3, min_samples=1, bucket_by=["brand"]),
                RollingMean(3, min_samples=1, bucket_by=["brand", "promo"]),
            ]
        },
    )
    fcst.fit(df, static_features=["brand"], **fit_kwargs)

    # Act
    full = fcst.predict(3, X_df=X_df)
    sub = fcst.predict(3, X_df=X_df, ids=["s1", "s3"])

    # Assert
    _assert_subset_matches_full(sub=sub, full=full, ids=["s1", "s3"])
    with pytest.raises(ValueError, match=r"Cannot use `ids`.*brand"):
        fcst.predict(3, X_df=X_df, ids=["s1"])


def test_predict_ids_with_target_transforms_and_update() -> None:
    # Arrange
    df = _panel("pandas", n_series=4, n_times=14, seed=41).drop(columns="promo")
    fcst_tt = MLForecast(
        models=[LinearRegression()],
        freq=1,
        lags=[1],
        target_transforms=[Differences([1])],
        lag_transforms={
            1: [
                RollingMean(3, min_samples=1, bucket_by=["brand"]),
                ExpandingMean(bucket_by=["brand"]),
            ]
        },
    )
    fcst_tt.fit(df, static_features=["brand"])

    # Act & Assert: target transforms with grouped pooled subset.
    full_tt = fcst_tt.predict(3)
    _assert_subset_matches_full(
        sub=fcst_tt.predict(3, ids=["s0", "s2"]),
        full=full_tt,
        ids=["s0", "s2"],
    )

    # Without target_transforms, update() adds new series to existing and new
    # groups.
    fcst = MLForecast(
        models=[LinearRegression()],
        freq=1,
        lags=[1],
        lag_transforms={
            1: [
                RollingMean(3, min_samples=1, bucket_by=["brand"]),
                ExpandingMean(bucket_by=["brand"]),
            ]
        },
    )
    fcst.fit(df, static_features=["brand"])
    rng = np.random.default_rng(42)
    last = int(df["ds"].max())
    upd_existing = pd.DataFrame(
        [
            (sid, t, float(rng.normal(10, 1.0)), i % 2)
            for i, sid in enumerate(["s0", "s1", "s2", "s3"])
            for t in range(last + 1, last + 4)
        ],
        columns=["unique_id", "ds", "y", "brand"],
    )
    upd_new = pd.DataFrame(
        [
            (sid, t, float(rng.normal(12, 1.0)), br)
            for sid, br in [("s4", 0), ("s5", 2)]
            for t in range(last + 1, last + 4)
        ],
        columns=["unique_id", "ds", "y", "brand"],
    )
    fcst.update(pd.concat([upd_existing, upd_new], ignore_index=True))

    # s0, s2 is no longer complete for brand=0 because s4 joined brand=0.
    with pytest.raises(ValueError, match=r"Cannot use `ids`.*brand.*s4"):
        fcst.predict(3, ids=["s0", "s2"])

    full_after = fcst.predict(3)
    _assert_subset_matches_full(
        sub=fcst.predict(3, ids=["s0", "s2", "s4"]),
        full=full_after,
        ids=["s0", "s2", "s4"],
    )
    _assert_subset_matches_full(
        sub=fcst.predict(3, ids=["s5"]),
        full=full_after,
        ids=["s5"],
    )


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_predict_ids_edge_cases_and_state_restoration(engine: str) -> None:
    # Arrange
    df_pd = _panel("pandas", n_series=4, n_times=12, seed=51)
    df = _to_engine(df_pd, engine)
    X_df = _to_engine(_future(df_pd, 3, seed=52), engine)

    fcst = MLForecast(
        models=[HistGradientBoostingRegressor(max_iter=5, random_state=0)],
        freq=1,
        lags=[1],
        lag_transforms={
            1: [
                RollingMean(3, min_samples=1, bucket_by=["brand"]),
                ExpandingMean(bucket_by=["brand", "promo"]),
            ]
        },
    )
    fcst.fit(df, static_features=["brand"], dropna=False)
    baseline = fcst.predict(3, X_df=X_df)

    # Act & Assert: empty ids and unseen ids raise cleanly.
    with pytest.raises(ValueError, match="cannot be empty"):
        fcst.predict(3, X_df=X_df, ids=[])
    with pytest.raises(ValueError, match="weren't seen during training"):
        fcst.predict(3, X_df=X_df, ids=["s0", "missing_id"])

    # All ids (out-of-order + duplicates) matches full predict.
    all_dup = fcst.predict(3, X_df=X_df, ids=["s3", "s0", "s2", "s1", "s0"])
    pd.testing.assert_frame_equal(_to_pandas(all_dup), _to_pandas(baseline))

    # Failed predict calls (partial group, missing X_df, callback error, or
    # subsetting error) must leave ts and pooled states completely intact.
    with pytest.raises(ValueError, match="Cannot use `ids`"):
        fcst.predict(3, X_df=X_df, ids=["s0"])
    with pytest.raises(ValueError, match="X_df is required"):
        fcst.predict(3, ids=["s0", "s2"])

    def _boom(_x: Any) -> Any:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        fcst.predict(3, X_df=X_df, ids=["s0", "s2"], before_predict_callback=_boom)

    # Simulate a failure in GroupedArray.take to verify state rollback.
    with patch.object(fcst.ts.ga, "take", side_effect=RuntimeError("take boom")):
        with pytest.raises(RuntimeError, match="take boom"):
            fcst.predict(3, X_df=X_df, ids=["s0", "s2"])

    after = fcst.predict(3, X_df=X_df)
    pd.testing.assert_frame_equal(_to_pandas(after), _to_pandas(baseline))

    # Plain MLForecast without pooled transforms still rejects empty ids and
    # supports partial subsets.
    fcst_plain = MLForecast(models=[LinearRegression()], freq=1, lags=[1])
    fcst_plain.fit(df, static_features=["brand"])
    with pytest.raises(ValueError, match="cannot be empty"):
        fcst_plain.predict(3, X_df=X_df, ids=[])
    full_plain = fcst_plain.predict(3, X_df=X_df)
    sub_plain = fcst_plain.predict(3, X_df=X_df, ids=["s0"])
    _assert_subset_matches_full(sub=sub_plain, full=full_plain, ids=["s0"])


def test_predict_ids_non_string_and_polars_categorical_ids() -> None:
    # Arrange
    rng = np.random.default_rng(61)
    n_times = 10
    df_int = pd.DataFrame(
        [
            (uid, t, float(rng.normal(10 + uid, 1.0)), uid % 2)
            for uid in [10, 11, 12, 13]
            for t in range(n_times)
        ],
        columns=["unique_id", "ds", "y", "brand"],
    )
    fcst_int = MLForecast(
        models=[LinearRegression()],
        freq=1,
        lags=[1],
        lag_transforms={1: [RollingMean(3, min_samples=1, bucket_by=["brand"])]},
    )
    fcst_int.fit(df_int, static_features=["brand"])

    # Act & Assert: integer IDs in pandas.
    full_int = fcst_int.predict(3)
    _assert_subset_matches_full(
        sub=fcst_int.predict(3, ids=[10, 12]),
        full=full_int,
        ids=[10, 12],
    )
    with pytest.raises(ValueError, match=r"Cannot use `ids`.*12"):
        fcst_int.predict(3, ids=[10])

    # Polars Categorical IDs.
    df_cat = pl.from_pandas(
        _panel("pandas", n_series=4, n_times=10, seed=62).drop(columns="promo")
    ).with_columns(pl.col("unique_id").cast(pl.Categorical))
    fcst_cat = MLForecast(
        models=[LinearRegression()],
        freq=1,
        lags=[1],
        lag_transforms={1: [RollingMean(3, min_samples=1, bucket_by=["brand"])]},
    )
    fcst_cat.fit(df_cat, static_features=["brand"])
    full_cat = fcst_cat.predict(3)
    _assert_subset_matches_full(
        sub=fcst_cat.predict(3, ids=["s0", "s2"]),
        full=full_cat,
        ids=["s0", "s2"],
    )
    with pytest.raises(ValueError, match=r"Cannot use `ids`.*s2"):
        fcst_cat.predict(3, ids=["s0"])


def test_predict_ids_mixed_target_and_callable_lag_transforms() -> None:
    # Arrange
    def _scale_lag(x: np.ndarray, factor: float) -> np.ndarray:
        return x * factor

    def _boom(_x: Any) -> Any:
        raise RuntimeError("boom")

    df = _panel("pandas", n_series=4, n_times=14, seed=71).drop(columns="promo")
    fcst = MLForecast(
        models=[LinearRegression()],
        freq=1,
        lags=[1],
        target_transforms=[
            GlobalSklearnTransformer(StandardScaler()),
            Differences([1]),
        ],
        lag_transforms={
            1: [
                RollingMean(3, min_samples=1, bucket_by=["brand"]),
                ExpandingMean(),
                (_scale_lag, 0.5),
            ]
        },
    )
    fcst.fit(df, static_features=["brand"])
    full = fcst.predict(3)
    assert fcst.ts.target_transforms is not None
    orig_global_tfm, orig_diff_tfm = fcst.ts.target_transforms
    orig_pooled_states = fcst.ts._pooled_states
    orig_transform_keys = list(fcst.ts.transforms)

    def _assert_restored() -> None:
        assert fcst.ts.target_transforms is not None
        assert fcst.ts.target_transforms[0] is orig_global_tfm
        assert fcst.ts.target_transforms[1] is orig_diff_tfm
        assert fcst.ts._pooled_states is orig_pooled_states
        assert fcst.ts._pooled_states[("brand",)].n_buckets == 2
        assert list(fcst.ts.transforms) == orig_transform_keys
        assert len(fcst.ts.uids) == 4
        pd.testing.assert_frame_equal(fcst.predict(3), full)

    # Act
    sub = fcst.predict(3, ids=["s0", "s2"])

    # Assert
    _assert_subset_matches_full(sub=sub, full=full, ids=["s0", "s2"])
    _assert_restored()

    with pytest.raises(RuntimeError, match="boom"):
        fcst.predict(3, ids=["s0", "s2"], before_predict_callback=_boom)
    _assert_restored()
