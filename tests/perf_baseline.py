"""Time and per-phase peak memory of fit, predict and cross_validation (Linux only).

    python tests/perf_baseline.py [--append] <out.json>

Only uses call forms valid both before and after 2.0, so the same harness can
measure the baseline and the pilot; hence no static features.
"""

import argparse
import ctypes
import gc
import json
import multiprocessing
import os
import sys
import time

os.environ.update(
    dict.fromkeys(
        [
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "POLARS_MAX_THREADS",
        ],
        "1",
    )
)
# polars' jemalloc returns freed memory on a timer, which made its peak RSS vary
os.environ["_RJEM_MALLOC_CONF"] = "dirty_decay_ms:0,muzzy_decay_ms:0"

N_SERIES = int(os.environ.get("MLF_PERF_SERIES", 5_000))
REPEATS = int(os.environ.get("MLF_PERF_REPEATS", 3))
H = 14
PREDICT_CALLS = 100
# direct trains a model per horizon, so it needs fewer series to take long enough
CONFIGS = {
    "recursive": N_SERIES,
    "direct": N_SERIES * 2 // 5,
    "polars": N_SERIES,
    "polars_direct": N_SERIES * 2 // 5,
}
_LIBC = ctypes.CDLL("libc.so.6")


def _status_mb(key):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(f"{key}:"):
                return int(line.split()[1]) / 1024


def _reset_peak():
    """Reset the peak RSS to the current RSS, which is returned."""
    # drop what earlier phases freed, so the peak doesn't depend on their garbage
    gc.collect()
    _LIBC.malloc_trim(0)
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")
    return _status_mb("VmRSS")


def _data(name, n_series):
    import polars as pl
    from utilsforecast.data import generate_series

    df = generate_series(n_series, freq="D", min_length=500, max_length=1_000)
    return pl.from_pandas(df) if name.startswith("polars") else df


def _forecaster(name):
    from sklearn.linear_model import LinearRegression

    from mlforecast import MLForecast
    from mlforecast.lag_transforms import ExpandingMean, RollingMean
    from mlforecast.target_transforms import Differences, LocalStandardScaler

    polars = name.startswith("polars")
    return MLForecast(
        models=[LinearRegression()],
        freq="1d" if polars else "D",
        lags=[1, 7, 14],
        lag_transforms={1: [ExpandingMean(), RollingMean(7)], 7: [RollingMean(28)]},
        date_features=["weekday" if polars else "dayofweek", "month"],
        target_transforms=[Differences([1]), LocalStandardScaler()],
    )


def _phases(name, df):
    from mlforecast.utils import PredictionIntervals

    fcst = _forecaster(name)
    extra = {"horizons": list(range(1, H + 1))} if name.endswith("direct") else {}

    def predict():
        for _ in range(PREDICT_CALLS):
            fcst.predict(h=H, level=[80, 95])

    return [
        (
            "fit",
            lambda: fcst.fit(
                df,
                prediction_intervals=PredictionIntervals(n_windows=2, h=H),
                **extra,
            ),
        ),
        ("predict", predict),
        (
            "cross_validation",
            lambda: fcst.cross_validation(df=df, h=H, n_windows=3, **extra),
        ),
    ]


def _add_samples(results, phase, samples):
    current = results.setdefault(phase, {})
    for metric, values in samples.items():
        current.setdefault(metric, []).extend(values)


def _child(conn, name):
    for _, run in _phases(name, _data(name, 20)):
        run()
    df = _data(name, CONFIGS[name])
    results = {}
    for _ in range(REPEATS):
        # a fresh forecaster, so every repeat starts from the same state
        for phase, run in _phases(name, df):
            start_mb = _reset_peak()
            start = time.perf_counter()
            run()
            seconds = time.perf_counter() - start
            growth = _status_mb("VmHWM") - start_mb
            _add_samples(
                results,
                phase,
                {"seconds": [round(seconds, 4)], "growth_mb": [round(growth, 1)]},
            )
    conn.send(results)
    conn.close()


def _measure(name):
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(child, name))
    proc.start()
    child.close()
    try:
        return parent.recv()
    finally:
        proc.join()
        if proc.exitcode != 0:
            raise RuntimeError(f"{name}: child exited {proc.exitcode}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument(
        "--append", action="store_true", help="add the samples to an existing file"
    )
    args = parser.parse_args()
    import mlforecast

    out = {
        # the children import the same copy, since they get the same sys.path
        "mlforecast": os.path.dirname(mlforecast.__file__),
        "n_series": N_SERIES,
        "repeats": REPEATS,
        "configs": {},
    }
    if args.append and os.path.exists(args.out):
        with open(args.out) as f:
            prev = json.load(f)
        if any(prev[key] != out[key] for key in ("mlforecast", "n_series", "repeats")):
            sys.exit(f"{args.out} is from a different mlforecast or run size")
        out["configs"] = prev["configs"]
    for name in CONFIGS:
        results = out["configs"].setdefault(name, {})
        for phase, samples in _measure(name).items():
            _add_samples(results, phase, samples)
        print(name, results, file=sys.stderr)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
