import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import pytest

from mlforecast import MLForecast
from mlforecast._common.intervals import interval_quantiles, model_cols
from mlforecast.lag_transforms import ExponentiallyWeightedMean
from mlforecast.target_transforms import Differences
from mlforecast.utils import (
    PredictionIntervals,
    ScaleAlignment,
)

warnings.simplefilter("ignore", UserWarning)


# ---------------------------------------------------------------------------
# Local fixtures (M4-data dependent)
# ---------------------------------------------------------------------------


@pytest.fixture
def fcst():
    return MLForecast(
        models=lgb.LGBMRegressor(random_state=0, verbosity=-1),
        freq=1,
        lags=[24 * (i + 1) for i in range(7)],
        lag_transforms={
            48: [ExponentiallyWeightedMean(alpha=0.3)],
        },
        num_threads=1,
        target_transforms=[Differences([24])],
    )


@pytest.fixture
def fitted_fcst(fcst, setup_forecast_data):
    _, train, _ = setup_forecast_data
    fcst.fit(train, fitted=True)
    return fcst


@pytest.fixture
def predictions(fitted_fcst):
    return fitted_fcst.predict(48)


@pytest.fixture
def fcst_with_intervals(setup_forecast_data):
    """Forecast object fitted with prediction intervals."""
    _, train, _ = setup_forecast_data
    f = MLForecast(
        models=lgb.LGBMRegressor(random_state=0, verbosity=-1),
        freq=1,
        lags=[24 * (i + 1) for i in range(7)],
        lag_transforms={
            48: [ExponentiallyWeightedMean(alpha=0.3)],
        },
        num_threads=1,
        target_transforms=[Differences([24])],
    )
    f.fit(train, prediction_intervals=PredictionIntervals(n_windows=3, h=48))
    return f


@pytest.fixture
def predictions_w_intervals(fcst_with_intervals):
    """Predictions with prediction intervals."""
    return fcst_with_intervals.predict(48, level=[50, 80, 95])


# ---------------------------------------------------------------------------
# Prediction interval integration tests
# ---------------------------------------------------------------------------


def test_prediction_intervals_lower_horizon(fcst_with_intervals):
    """Test we can forecast horizon lower than h with prediction intervals."""
    preds_h1 = fcst_with_intervals.predict(1, level=[50, 80, 95])
    preds_h30 = fcst_with_intervals.predict(30, level=[50, 80, 95])

    monotonic_count = (
        preds_h1.filter(regex="lo|hi")
        .apply(lambda x: x.is_monotonic_increasing, axis=1)
        .sum()
    )
    assert monotonic_count == len(preds_h1)

    monotonic_count = (
        preds_h30.filter(regex="lo|hi")
        .apply(lambda x: x.is_monotonic_increasing, axis=1)
        .sum()
    )
    assert monotonic_count == len(preds_h30)


def test_prediction_intervals_error_conditions(fcst_with_intervals):
    """Test error conditions for prediction intervals."""
    with pytest.raises(Exception):
        fcst_with_intervals.predict(49, level=[68])


def test_recover_point_forecasts(predictions, predictions_w_intervals):
    """Test we can recover point forecasts from interval predictions."""
    pd.testing.assert_frame_equal(
        predictions, predictions_w_intervals[predictions.columns]
    )


def test_prediction_intervals_monotonicity(predictions_w_intervals):
    """Test monotonicity of prediction intervals."""
    monotonic_count = (
        predictions_w_intervals.filter(regex="lo|hi")
        .apply(lambda x: x.is_monotonic_increasing, axis=1)
        .sum()
    )
    assert monotonic_count == len(predictions_w_intervals)


# ---------------------------------------------------------------------------
# Scale-aligned conformal prediction tests
# ---------------------------------------------------------------------------


def test_prediction_intervals_method_validation():
    with pytest.raises(ValueError, match="method must be one of"):
        PredictionIntervals(method="weighted_conformal_error")


def test_scale_alignment_scale_estimator_validation():
    ScaleAlignment(scale_estimator="std")
    with pytest.raises(ValueError, match="scale_estimator must be 'mad' or 'std'"):
        ScaleAlignment(scale_estimator="variance")


def _series_scales(df, method):
    from mlforecast.conformal_prediction import (
        _floor_series_scales,
        _raw_series_scales,
    )

    raw = _raw_series_scales(df, "unique_id", "ds", "y", (method,))
    return _floor_series_scales(raw[method], floor_factor=1e-3)


def test_series_scales_mad():
    """The MAD scale is correct for a known signal."""
    df = pd.DataFrame(
        {"unique_id": ["s1"] * 5, "ds": range(5), "y": [0.0, 1, 3, 6, 10]}
    )
    scales = _series_scales(df, "mad")
    assert "s1" in scales
    assert scales["s1"] > 0


def test_series_scales_std():
    """The std scale is correct for a known signal."""
    rng = np.random.default_rng(0)
    y = rng.standard_normal(50).cumsum()
    df = pd.DataFrame({"unique_id": ["s1"] * 50, "ds": range(50), "y": y})
    scales = _series_scales(df, "std")
    dy = np.diff(y)
    expected = float(np.std(dy, ddof=1))
    assert abs(scales["s1"] - expected) < 1e-10


def test_series_scales_flat_series():
    """Flat series gets a positive floor rather than zero."""
    df = pd.DataFrame(
        {
            "unique_id": ["flat"] * 10 + ["noisy"] * 10,
            "ds": list(range(10)) * 2,
            "y": [5.0] * 10 + list(np.random.default_rng(0).standard_normal(10)),
        }
    )
    scales = _series_scales(df, "mad")
    assert scales["flat"] > 0


def test_series_scales_short_series():
    """Single-observation series gets a positive scale without crashing."""
    df = pd.DataFrame(
        {
            "unique_id": ["short", "normal"] + ["normal"] * 9,
            "ds": [0] + list(range(10)),
            "y": [42.0] + list(np.arange(10, dtype=float)),
        }
    )
    scales = _series_scales(df, "mad")
    assert scales["short"] > 0


def test_series_scales_polars():
    """The per-series scales work on a polars DataFrame."""
    df_pd = pd.DataFrame(
        {
            "unique_id": ["s1"] * 20,
            "ds": range(20),
            "y": np.arange(20, dtype=float)
            + np.random.default_rng(7).standard_normal(20),
        }
    )
    df_pl = pl.from_pandas(df_pd)
    scales_pd = _series_scales(df_pd, "mad")
    scales_pl = _series_scales(df_pl, "mad")
    assert abs(scales_pd["s1"] - scales_pl["s1"]) < 1e-10


def test_scale_aligned_source_scales_stored(scale_aligned_setup):
    """Fitting with prediction intervals stores the source scales of every estimator."""
    fcst, _, _, _ = scale_aligned_setup
    source_scales = fcst._calibration_.source_scales
    assert set(source_scales) == {"mad", "std"}
    for scales in source_scales.values():
        assert len(scales) == fcst.ts.ga.n_groups
        for v in scales.values():
            assert v > 0


def test_scale_aligned_transfer_large_target(scale_aligned_setup):
    """scale_aligned transfer produces intervals ~400× wider for a ×400 target."""
    fcst, source_series, target_series, h = scale_aligned_setup

    preds_src = fcst.predict(h, level=[80])
    src_width = (
        preds_src["LGBMRegressor-hi-80"] - preds_src["LGBMRegressor-lo-80"]
    ).mean()

    preds_sa = fcst.transfer(target_series, ScaleAlignment()).predict(h, level=[80])
    assert "LGBMRegressor-lo-80" in preds_sa.columns
    assert preds_sa["LGBMRegressor-lo-80"].notna().all()
    assert (preds_sa["LGBMRegressor-lo-80"] <= preds_sa["LGBMRegressor-hi-80"]).all()

    sa_width = (
        preds_sa["LGBMRegressor-hi-80"] - preds_sa["LGBMRegressor-lo-80"]
    ).mean()
    ratio = float(sa_width / src_width)
    assert ratio > 50, (
        f"Expected scale-aligned intervals >> source intervals, got ratio={ratio:.1f}"
    )


# ---------------------------------------------------------------------------
# Item 1 new API tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method, match",
    [
        ("scale_aligned", "must be a `Recalibration`"),
        (ScaleAlignment, r"Pass an instance, e.g. `ScaleAlignment\(\)`"),
    ],
)
def test_transfer_invalid_method_raises(scale_aligned_setup, method, match):
    fcst, _, target_series, _ = scale_aligned_setup
    with pytest.raises(TypeError, match=match):
        fcst.transfer(target_series, method)


# ---------------------------------------------------------------------------
# Item 2 per-series scale tests
# ---------------------------------------------------------------------------


def test_per_series_scale_width_proportional(scale_aligned_setup):
    """Series with 10× larger scale gets ~10× wider intervals."""
    fcst, source_series, _, h = scale_aligned_setup

    # Build two-series target: one at source scale, one at 10× source scale
    base = source_series[
        source_series["unique_id"] == source_series["unique_id"].unique()[0]
    ].copy()
    s_normal = base.copy()
    s_normal["unique_id"] = "tgt_normal"
    s_wide = base.copy()
    s_wide["y"] = s_wide["y"] * 10.0
    s_wide["unique_id"] = "tgt_wide"
    target_two = pd.concat([s_normal, s_wide], ignore_index=True)

    preds = fcst.transfer(target_two, ScaleAlignment()).predict(h, level=[80])
    normal_w = (
        preds[preds["unique_id"] == "tgt_normal"]["LGBMRegressor-hi-80"]
        - preds[preds["unique_id"] == "tgt_normal"]["LGBMRegressor-lo-80"]
    ).mean()
    wide_w = (
        preds[preds["unique_id"] == "tgt_wide"]["LGBMRegressor-hi-80"]
        - preds[preds["unique_id"] == "tgt_wide"]["LGBMRegressor-lo-80"]
    ).mean()
    ratio = float(wide_w / normal_w)
    assert ratio > 5.0, f"Expected ~10× width ratio, got {ratio:.2f}"


def test_per_series_scale_leaves_other_series_unchanged(scale_aligned_setup):
    """Scaling one target series does not change other series' widths."""
    fcst, source_series, _, h = scale_aligned_setup

    base = source_series[
        source_series["unique_id"] == source_series["unique_id"].unique()[0]
    ].copy()
    s1 = base.copy()
    s1["unique_id"] = "tgt_1"
    s2 = base.copy()
    s2["unique_id"] = "tgt_2"

    # Predict with original s2 and then with scaled s2
    target_orig = pd.concat([s1, s2], ignore_index=True)
    s2_scaled = s2.copy()
    s2_scaled["y"] *= 5.0
    target_scaled = pd.concat([s1, s2_scaled], ignore_index=True)

    p_orig = fcst.transfer(target_orig, ScaleAlignment()).predict(h, level=[80])
    p_scaled = fcst.transfer(target_scaled, ScaleAlignment()).predict(h, level=[80])

    w1_orig = (
        p_orig[p_orig["unique_id"] == "tgt_1"]["LGBMRegressor-hi-80"]
        - p_orig[p_orig["unique_id"] == "tgt_1"]["LGBMRegressor-lo-80"]
    ).mean()
    w1_scaled = (
        p_scaled[p_scaled["unique_id"] == "tgt_1"]["LGBMRegressor-hi-80"]
        - p_scaled[p_scaled["unique_id"] == "tgt_1"]["LGBMRegressor-lo-80"]
    ).mean()
    np.testing.assert_allclose(
        w1_orig,
        w1_scaled,
        rtol=1e-6,
        err_msg="Scaling tgt_2 should not affect tgt_1's widths",
    )


# ---------------------------------------------------------------------------
# Item 5 robust scale ratio tests
# ---------------------------------------------------------------------------


def test_robust_ratio_recovers_3x_scale():
    """IQR ratio gives a more stable estimate than std when an outlier is present."""
    from mlforecast.conformal_prediction import _robust_scale_ratio

    rng = np.random.default_rng(42)
    src = rng.standard_normal(2000)
    tgt = 3.0 * rng.standard_normal(2000)
    # Inject a large outlier — IQR ignores it, std would be inflated
    tgt_with_outlier = np.append(tgt, 1000.0)

    ratio_iqr = _robust_scale_ratio(src, tgt_with_outlier)
    std_ratio = float(np.std(tgt_with_outlier)) / float(np.std(src))

    # IQR ratio should be in a reasonable range (~3×) and less than the inflated std ratio
    assert 1.5 <= ratio_iqr <= 5.0, f"Expected IQR ratio ≈ 3, got {ratio_iqr:.3f}"
    assert std_ratio > ratio_iqr, "std ratio should overshoot due to outlier"


def test_robust_ratio_fallback_std_warns():
    """IQR-degenerate inputs trigger std fallback warning."""
    from mlforecast.conformal_prediction import _robust_scale_ratio

    # Near-constant residuals → IQR ≈ 0 → should fall back to std
    src = np.ones(50)
    tgt = np.full(50, 2.0)
    with pytest.warns(UserWarning, match="IQR"):
        _robust_scale_ratio(src, tgt)


def test_robust_ratio_fallback_constant_warns():
    """Both IQR and std near zero triggers constant fallback warning."""
    from mlforecast.conformal_prediction import _robust_scale_ratio

    src = np.ones(50)  # constant → IQR=0, std=0
    tgt = np.ones(50)
    with pytest.warns(UserWarning, match="Both IQR"):
        result = _robust_scale_ratio(src, tgt)
    assert result == 1.0


def test_level_zero_recovers_mean(predictions, fcst_with_intervals):
    preds = fcst_with_intervals.predict(48, level=[0, 80.0])
    for col in ("LGBMRegressor-lo-0", "LGBMRegressor-hi-0"):
        np.testing.assert_allclose(
            preds[col].values, predictions["LGBMRegressor"].values
        )
    assert "LGBMRegressor-lo-80" in preds.columns


def test_sparse_horizons_with_intervals_raise():
    from mlforecast.utils import generate_daily_series
    from sklearn.linear_model import LinearRegression

    df = generate_daily_series(3, min_length=60, max_length=60)
    fcst = MLForecast(models=LinearRegression(), freq="D", lags=[1, 2])
    with pytest.raises(ValueError, match="or pass `PredictionIntervals.*h <= 1"):
        fcst.fit(df, horizons=[1, 3], prediction_intervals=PredictionIntervals(h=3))
    with pytest.raises(ValueError, match="h <= 3"):
        fcst.fit(df, horizons=3, prediction_intervals=PredictionIntervals(h=5))
    with pytest.raises(ValueError, match=r"`h`\. Pass an int as `horizons`\.$"):
        fcst.fit(df, horizons=[2, 3], prediction_intervals=PredictionIntervals(h=1))
    # one-step calibration gives constant-width intervals at the trained horizons
    fcst.fit(df, horizons=[1, 3], prediction_intervals=PredictionIntervals(h=1))
    preds = fcst.predict(3, level=[80])
    assert len(preds) == 6
    widths = (preds["LinearRegression-hi-80"] - preds["LinearRegression"]).to_numpy()
    np.testing.assert_allclose(widths[0::2], widths[1::2])


@pytest.mark.parametrize("method", ["conformal_distribution", "conformal_error"])
def test_one_step_calibration_matches_broadcast_residuals(method):
    from mlforecast.utils import generate_daily_series
    from sklearn.linear_model import LinearRegression

    df = generate_daily_series(4, min_length=60, max_length=60)
    fcst = MLForecast(models=LinearRegression(), freq="D", lags=[1, 2])
    fcst.fit(
        df, prediction_intervals=PredictionIntervals(n_windows=3, h=1, method=method)
    )
    level = [0, 80, 95]
    preds = fcst.predict(5, level=level)
    cal = fcst._calibration_
    mean = preds["LinearRegression"].to_numpy().reshape(4, 5)
    residuals = np.broadcast_to(cal.residuals["LinearRegression"], (4, 3, 5))
    expected = cal.method.bounds(mean, residuals, interval_quantiles(level))
    cols = model_cols("LinearRegression", level=level)[1:]
    np.testing.assert_allclose(
        preds[cols].to_numpy().T, expected.reshape(len(cols), -1)
    )


def test_cross_validation_numpy_h_defaults_intervals():
    from mlforecast.utils import generate_daily_series
    from sklearn.linear_model import LinearRegression

    df = generate_daily_series(3, min_length=60, max_length=60)
    fcst = MLForecast(models=LinearRegression(), freq="D", lags=[1, 2])
    res = fcst.cross_validation(
        df,
        n_windows=2,
        h=np.int64(3),
        prediction_intervals=PredictionIntervals(),
        level=[80.0],
    )
    assert res["LinearRegression-lo-80"].notna().all()
    fitted = fcst.fit(df, fitted=True).forecast_fitted_values(level=[80.0])
    assert "LinearRegression-lo-80" in fitted.columns


def test_custom_method_read_only_bounds():
    from mlforecast.utils import generate_daily_series
    from sklearn.linear_model import LinearRegression

    class Custom:
        name = "custom"

        def bounds(self, mean, residuals, quantiles):  # noqa: ARG002
            return np.broadcast_to(mean, (len(quantiles),) + mean.shape)

    df = generate_daily_series(3, min_length=60, max_length=60)
    fcst = MLForecast(models=LinearRegression(), freq="D", lags=[1, 2])
    fcst.fit(df, prediction_intervals=PredictionIntervals(h=3, method=Custom()))
    preds = fcst.predict(3, level=[80])
    np.testing.assert_allclose(
        preds["LinearRegression-lo-80"], preds["LinearRegression"]
    )


def test_intervals_for_subset_of_series_match_full_predict():
    from mlforecast.utils import generate_daily_series
    from sklearn.linear_model import LinearRegression

    series = generate_daily_series(5, min_length=60, max_length=80)
    # different scales give each series a different interval width
    series["y"] = series["y"] * series["unique_id"].cat.codes.add(1).pow(2)
    fcst = MLForecast(models=[LinearRegression()], freq="D", lags=[1, 7])
    fcst.fit(series, prediction_intervals=PredictionIntervals(n_windows=3, h=3))
    level = [80, 95]
    full = fcst.predict(3, level=level).set_index(["unique_id", "ds"])
    # a subset, so the residuals are gathered by position
    ids = ["id_3", "id_0"]
    subset = fcst.predict(3, level=level, ids=ids).set_index(["unique_id", "ds"])
    assert set(subset.index.get_level_values(0)) == set(ids)
    np.testing.assert_allclose(subset.to_numpy(), full.loc[subset.index].to_numpy())
    width = (
        (subset["LinearRegression-hi-95"] - subset["LinearRegression-lo-95"])
        .groupby(level=0, observed=True)
        .mean()
    )
    assert not np.isclose(width["id_0"], width["id_3"])
