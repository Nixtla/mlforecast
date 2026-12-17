"""Equivalence tests: vectorized per-series scales vs the frozen reference
in tests/_conformal_reference.py (rtol=1e-9)."""

import warnings

import numpy as np
import pandas as pd
import polars as pl
import pytest

import tests._conformal_reference as ref
from mlforecast import conformal_prediction as cp

warnings.simplefilter("ignore", UserWarning)

RTOL = 1e-9


# ---------------------------------------------------------------------------
# Synthetic data builders
# ---------------------------------------------------------------------------


def make_series_df(n_series=30, seed=0):
    """Long-format series df including length-1, length-2 and flat edge cases."""
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n_series):
        n = int(rng.integers(3, 60))
        frames.append(
            pd.DataFrame(
                {
                    "unique_id": f"id_{i:03d}",
                    "ds": np.arange(n),
                    "y": rng.normal(size=n).cumsum(),
                }
            )
        )
    frames.append(pd.DataFrame({"unique_id": "single", "ds": [0], "y": [3.5]}))
    frames.append(pd.DataFrame({"unique_id": "pair", "ds": [0, 1], "y": [1.0, 4.0]}))
    frames.append(pd.DataFrame({"unique_id": "flat", "ds": np.arange(10), "y": 2.0}))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 1. _raw_series_scales + _floor_series_scales
# ---------------------------------------------------------------------------


def make_scales_df(backend, id_dtype, shuffle):
    df = make_series_df()
    if id_dtype == "int":
        df["unique_id"] = pd.factorize(df["unique_id"])[0]
    if shuffle:
        df = df.sample(frac=1.0, random_state=0)
    if backend == "polars":
        df = pl.from_pandas(df)
        if id_dtype == "categorical":
            df = df.with_columns(pl.col("unique_id").cast(pl.Categorical))
    elif id_dtype == "categorical":
        df["unique_id"] = df["unique_id"].astype("category")
    return df


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize("id_dtype", ["str", "categorical", "int"])
@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("method", ["mad", "std"])
def test_series_scales_equiv(backend, id_dtype, shuffle, method):
    df = make_scales_df(backend, id_dtype, shuffle)
    expected = ref._compute_series_scales(df, "unique_id", "ds", "y", method=method)
    raw = cp._raw_series_scales(df, "unique_id", "ds", "y", (method,))
    actual = cp._floor_series_scales(raw[method], floor_factor=1e-3)
    assert set(actual) == set(expected)
    for uid in expected:
        np.testing.assert_allclose(
            actual[uid], expected[uid], rtol=RTOL, err_msg=str(uid)
        )


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize("id_dtype", ["str", "categorical", "int"])
@pytest.mark.parametrize("shuffle", [False, True])
def test_raw_series_scales(backend, id_dtype, shuffle):
    df = make_scales_df(backend, id_dtype, shuffle)
    raw = cp._raw_series_scales(df, "unique_id", "ds", "y", ("mad", "std"))
    pdf = df.to_pandas() if backend == "polars" else df
    expected = {"mad": {}, "std": {}}
    for uid, g in pdf.groupby("unique_id", observed=True):
        y = g.sort_values("ds")["y"].to_numpy()
        dy = np.diff(y)
        if dy.size == 0:
            expected["mad"][uid] = expected["std"][uid] = abs(y[0])
            continue
        expected["mad"][uid] = np.median(np.abs(dy - np.median(dy)))
        expected["std"][uid] = abs(dy[0]) if dy.size == 1 else np.std(dy, ddof=1)
    assert raw.keys() == expected.keys()
    for method in expected:
        assert raw[method].keys() == expected[method].keys()
        for uid, value in expected[method].items():
            np.testing.assert_allclose(
                raw[method][uid], value, rtol=RTOL, atol=1e-12, err_msg=str(uid)
            )
    single, pair, flat = make_scales_df("pandas", id_dtype, False)[
        "unique_id"
    ].unique()[-3:]
    assert raw["mad"][single] == raw["std"][single] == 3.5
    assert raw["std"][pair] == 3.0
    assert raw["mad"][flat] == raw["std"][flat] == 0.0


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_raw_series_scales_large_int_target(backend):
    rng = np.random.default_rng(0)
    y = 30_000_000 + rng.integers(0, 7, size=200).cumsum()
    df = pd.DataFrame({"unique_id": "a", "ds": np.arange(y.size), "y": y})
    if backend == "polars":
        df = pl.from_pandas(df)
    raw = cp._raw_series_scales(df, "unique_id", "ds", "y", ("std",))
    np.testing.assert_allclose(raw["std"]["a"], np.std(np.diff(y), ddof=1), rtol=RTOL)
