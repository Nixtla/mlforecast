import math

import numpy as np
import pytest

from mlforecast._common.intervals import (
    ConformalDistribution,
    ConformalError,
    PredictionIntervals,
    conformal_quantile,
    format_level,
    format_quantile,
    interval_quantiles,
    level_to_quantiles,
    model_cols,
    quantiles_to_level,
)
from mlforecast._common.sampling import bootstrap_paths, conformal_paths


def test_format():
    assert format_level(95.0) == 95 and isinstance(format_level(95.0), int)
    assert format_level(99.5) == 99.5
    assert format_level(np.float32(80.1)) == 80.1
    assert format_quantile(0.1) == "0.1"
    assert format_quantile(0.025) == "0.025"


def test_level_quantile_conversion():
    np.testing.assert_allclose(level_to_quantiles([80]), [0.1, 0.9])
    np.testing.assert_allclose(
        level_to_quantiles([95, 80, 80.0]), [0.025, 0.1, 0.9, 0.975]
    )
    assert quantiles_to_level([0.9, 0.1, 0.5, 0.025]) == [80, 95]


def test_model_cols_order_matches_interval_quantiles():
    cols = model_cols("m", level=[95.0, 80, 80], quantiles=[0.5, 0.1])
    assert cols == [
        "m",
        "m-lo-95",
        "m-lo-80",
        "m-hi-80",
        "m-hi-95",
        "m-ql0.1",
        "m-ql0.5",
    ]
    np.testing.assert_allclose(
        interval_quantiles([95.0, 80, 80]), [0.025, 0.1, 0.9, 0.975]
    )


def _rank(n, q, upper):
    # direct definition: k = ceil/floor((n + 1) q) clipped to [1, n]
    pos = round((n + 1) * q, 8)
    k = math.ceil(pos) if upper else math.floor(pos)
    return min(max(k, 1), n)


def _rank_quantile(scores, q, upper):
    return np.sort(scores)[_rank(len(scores), q, upper) - 1]


@pytest.mark.parametrize("n", [1, 2, 5, 19, 40])
def test_conformal_quantile(n):
    rng = np.random.default_rng(n)
    scores = rng.normal(size=(3, n, 4))
    qs = [0.025, 0.1, 0.5, 0.9, 0.975]
    for upper in (False, True):
        out = conformal_quantile(scores, qs, upper=upper, axis=1)
        assert out.shape == (len(qs), 3, 4)
        srt = np.sort(scores, axis=1)
        for i, q in enumerate(qs):
            np.testing.assert_array_equal(out[i], srt[:, _rank(n, q, upper) - 1])
    scalar = conformal_quantile(scores, 0.9, upper=True, axis=1)
    assert scalar.shape == (3, 4)
    with pytest.raises(ValueError, match="zero scores"):
        conformal_quantile(np.empty((0, 2)), 0.5, upper=True)


def test_conformal_quantile_is_an_order_statistic():
    # 19 scores at q=0.95: the 19th smallest, where np.quantile would interpolate
    scores = np.arange(1.0, 20.0)
    assert conformal_quantile(scores, 0.95, upper=True) == 19.0
    assert conformal_quantile(scores, 0.05, upper=False) == 1.0


def _sf_distribution(mean, scores, level):
    # statsforecast's _add_conformal_distribution_intervals for one series
    cuts = [(100 - lv) / 200 for lv in reversed(level)]
    cuts += [1 - (100 - lv) / 200 for lv in level]
    paths = np.vstack([mean - scores, mean + scores])
    upper = [False] * len(level) + [True] * len(level)
    return np.stack(
        [
            [_rank_quantile(paths[:, t], q, u) for t in range(mean.size)]
            for q, u in zip(cuts, upper)
        ]
    )


def _sf_error(mean, scores, level):
    margins = [
        np.array(
            [_rank_quantile(scores[:, t], lv / 100, True) for t in range(mean.size)]
        )
        for lv in level
    ]
    return np.stack([mean - m for m in reversed(margins)] + [mean + m for m in margins])


@pytest.mark.parametrize(
    "method, reference",
    [(ConformalDistribution(), _sf_distribution), (ConformalError(), _sf_error)],
)
def test_methods_match_statsforecast(method, reference):
    rng = np.random.default_rng(0)
    level = [50, 80, 95]
    mean = rng.normal(size=(4, 6))
    residuals = rng.normal(size=(4, 7, 6))
    bounds = method.bounds(mean, residuals, interval_quantiles(level))
    assert bounds.shape == (2 * len(level), 4, 6)
    assert (np.diff(bounds, axis=0) >= 0).all()
    for s in range(4):
        np.testing.assert_allclose(
            bounds[:, s], reference(mean[s], np.abs(residuals[s]), level)
        )


def test_prediction_intervals_validation_and_resolve():
    with pytest.raises(ValueError, match="at least two windows"):
        PredictionIntervals(n_windows=1)
    with pytest.raises(ValueError, match="method must be one of"):
        PredictionIntervals(method="weighted_conformal_error")
    with pytest.raises(ValueError, match="step_size must be a positive integer"):
        PredictionIntervals(2, 7, "conformal_error")
    with pytest.raises(TypeError, match="bounds"):
        PredictionIntervals(method=object())
    with pytest.raises(TypeError, match="instance"):
        PredictionIntervals(method=ConformalError)
    with pytest.raises(ValueError, match=r"PredictionIntervals\(h=...\)"):
        PredictionIntervals().resolve(None)

    resolved = PredictionIntervals().resolve(5)
    assert (resolved.h, resolved.step_size) == (5, 5)
    assert isinstance(resolved.method, ConformalDistribution)
    resolved = PredictionIntervals(h=3, step_size=1, method="conformal_error").resolve(
        5
    )
    assert (resolved.h, resolved.step_size) == (3, 1)
    assert isinstance(resolved.method, ConformalError)

    class Custom:
        name = "custom"

        def bounds(self, mean, residuals, quantiles):  # noqa: ARG002
            return np.broadcast_to(mean, (len(quantiles),) + mean.shape)

    custom = Custom()
    assert PredictionIntervals(method=custom).resolve(2).method is custom


def test_conformal_paths():
    rng = np.random.default_rng(0)
    mean = rng.normal(size=(3, 4))
    residuals = rng.normal(size=(3, 5, 4))
    paths = conformal_paths(mean, residuals, 50, np.random.default_rng(1))
    assert paths.shape == (50, 3, 4)
    # every path of a series is its mean plus one whole residual window
    for s in range(3):
        windows = residuals[s] + mean[s]
        for p in paths[:, s]:
            assert any(np.allclose(p, w) for w in windows)
    with pytest.raises(ValueError, match="mean must have shape"):
        conformal_paths(mean[:, :2], residuals, 1, rng)


def test_bootstrap_paths():
    last = np.array([[1.0, 2.0], [10.0, 20.0]])
    residuals = np.array([[0.5, -0.5], [1.0, -1.0]])

    def step(history):
        # random walk: the next mean is the last value
        return history[..., -1]

    paths = bootstrap_paths(step, last, residuals, 3, 100, np.random.default_rng(0))
    assert paths.shape == (100, 2, 3)
    steps = np.diff(
        np.concatenate([np.broadcast_to(last[:, -1:], (100, 2, 1)), paths], axis=2),
        axis=2,
    )
    np.testing.assert_allclose(np.abs(steps[:, 0]), 0.5)
    np.testing.assert_allclose(np.abs(steps[:, 1]), 1.0)
    with pytest.raises(ValueError, match="residuals must have shape"):
        bootstrap_paths(step, last, residuals[:1], 3, 1, np.random.default_rng(0))


@pytest.mark.parametrize("method", [ConformalDistribution(), ConformalError()])
def test_level_zero_is_the_mean(method):
    rng = np.random.default_rng(0)
    mean = rng.normal(size=(3, 4))
    bounds = method.bounds(
        mean, rng.normal(size=(3, 5, 4)), interval_quantiles([0, 80])
    )
    # lo-80, lo-0, hi-0, hi-80
    np.testing.assert_array_equal(bounds[1], mean)
    np.testing.assert_array_equal(bounds[2], mean)
    assert (bounds[0] <= mean).all() and (bounds[3] >= mean).all()


def test_prediction_intervals_numpy_ints():
    pi = PredictionIntervals(h=np.int64(7), step_size=np.int32(2))
    assert (pi.h, pi.step_size) == (7, 2) and type(pi.h) is int
    with pytest.raises(ValueError, match="h must be a positive integer"):
        PredictionIntervals(h=True)
