__all__ = [
    "validate_update_start_dates",
    "validate_continuity",
    "validate_update_df",
    "validate_df",
]


import reprlib
from typing import Optional, Tuple, Union

import narwhals as nw
import numpy as np
import pandas as pd
from utilsforecast.compat import DFType
from utilsforecast.processing import is_none, offset_times


def _index_to_series(x):
    """Wrap a ``pd.Index`` into a ``pd.Series`` (pass anything else through).

    ``pd.Index`` is not a valid narwhals input, so this normalizes
    ``uids``/``last_dates`` before ``nw.from_native``.
    """
    return pd.Series(x) if isinstance(x, pd.Index) else x


def _validate_no_null_times(df: DFType, time_col: str) -> None:
    if is_none(df[time_col]).any():
        raise ValueError(f"{time_col} column contains null values.")


def validate_update_start_dates(
    df: DFType,
    id_col: str,
    time_col: str,
    last_dates_df: DFType,
    freq: Union[str, int],
) -> Tuple[bool, DFType]:
    """Check that each series in df starts at the expected timestamp (last_date + freq).

    Args:
        df: New observations DataFrame (pandas or polars)
        id_col: Name of the ID column
        time_col: Name of the timestamp column
        last_dates_df: DataFrame with id_col and '_last' columns containing the last
            known timestamp for each series
        freq: Frequency specification. For pandas DataFrames use pandas offset
            strings (e.g. 'D', 'h'). For polars DataFrames use polars duration
            strings (e.g. '1d', '1h'). Pass an integer for integer time columns.

    Returns:
        Tuple of (severity, bad_df):
            - has_issues: False if all series start at the expected timestamp, True otherwise
            - bad_df: DataFrame with id_col for series with invalid start dates (empty if False)
    """
    if df.shape[0] == 0:
        return (False, df[[id_col]].head(0))

    nw_df = nw.from_native(df, eager_only=True)
    nw_last = nw.from_native(last_dates_df, eager_only=True)

    df_sorted = nw_df.sort([id_col, time_col])
    stats = (
        df_sorted.group_by(id_col)
        .agg(nw.col(time_col).min().alias("_min"))
        .sort(id_col)
    )

    expected_start_native = offset_times(nw_last["_last"].to_native(), freq, 1)
    expected_start_nw = nw.from_native(expected_start_native, series_only=True).alias(
        "_expected_start"
    )

    expected_df = nw_last.with_columns(
        expected_start_nw, nw.col(id_col).cast(nw.String)
    ).select([id_col, "_expected_start"])
    stats = stats.with_columns(nw.col(id_col).cast(nw.String))
    stats = stats.join(expected_df, on=id_col, how="left")

    bad = stats.filter(
        ~nw.col("_expected_start").is_null()
        & (nw.col("_min") != nw.col("_expected_start"))
    ).select([id_col])

    bad_native = nw.to_native(bad)
    if bad.shape[0] > 0:
        return (True, bad_native)
    return (False, bad_native)


# copy of utilsforecast.processing._sorted_run_starts (unreleased as of 0.2.17)
def _sorted_run_starts(
    id_changed: np.ndarray, times: np.ndarray
) -> Optional[np.ndarray]:
    starts = np.flatnonzero(np.append(True, id_changed))
    if 2 * starts.size > times.size:
        return None
    if not ((times[1:] > times[:-1]) | id_changed).all():
        return None
    return starts


def _sorted_pandas_continuity(
    df: pd.DataFrame,
    id_col: str,
    time_col: str,
    freq: Union[str, int],
) -> Optional[Tuple[bool, pd.DataFrame]]:
    """`validate_continuity` for a pandas frame already sorted by id and time.

    One linear pass instead of a group_by with ``n_unique``. Returns None when the
    rows aren't sorted, have duplicate times or null ids, or the dtypes aren't
    handled, to use the general path.
    """
    ids = df[id_col]
    times = df[time_col]
    if pd.api.types.is_datetime64_any_dtype(times):
        if isinstance(freq, int):
            return None
        t = times.array.asi8
        unit = times.dt.unit
    elif pd.api.types.is_integer_dtype(times) and isinstance(freq, int):
        t = times.to_numpy()
        unit = None
    else:
        return None
    if isinstance(ids.dtype, pd.CategoricalDtype):
        id_vals = ids.cat.codes.to_numpy()
    else:
        id_vals = ids.to_numpy()
    try:
        # comparing object arrays is slow, so reject shuffled frames on a prefix first
        head = id_vals[:1000]
        head_changed = np.asarray(head[1:] != head[:-1], dtype=bool)
        if _sorted_run_starts(head_changed, t[:1000]) is None:
            return None
        id_changed = np.asarray(id_vals[1:] != id_vals[:-1], dtype=bool)
    except TypeError:  # pd.NA has no truth value
        return None
    starts = _sorted_run_starts(id_changed, t)
    if starts is None:
        return None
    # NaN != NaN, so a null id can only show up as a run id
    run_ids = id_vals[starts]
    if not pd.Index(run_ids).is_unique:
        return None
    if isinstance(ids.dtype, pd.CategoricalDtype):
        if (run_ids < 0).any():
            return None
    elif pd.isna(run_ids).any():
        return None
    ends = np.append(starts[1:], t.size) - 1
    n_steps = ends - starts
    if unit is None:
        ok = t[starts] + n_steps * freq == t[ends]
    else:
        offset = pd.tseries.frequencies.to_offset(freq)
        if isinstance(offset, pd.offsets.Tick):
            nanos = np.timedelta64(pd.Timedelta(offset))
            step_size = nanos.astype(f"m8[{unit}]").astype(np.int64)
            ok = t[starts] + n_steps * step_size == t[ends]
        else:
            first = times.iloc[starts].reset_index(drop=True)
            last = times.iloc[ends].reset_index(drop=True)
            ok = (offset_times(first, offset, n_steps) == last).to_numpy()
    bad_df = ids.iloc[starts[~ok]].reset_index(drop=True).to_frame()
    return not ok.all(), bad_df


def validate_continuity(
    df: DFType,
    id_col: str,
    time_col: str,
    freq: Union[str, int],
) -> Tuple[bool, DFType]:
    """Check for gaps or duplicate timestamps within time series data.

    For each series, verifies that n_unique timestamps equals the expected span
    (offset_times(min, freq, n_unique-1) == max) and that there are no duplicates
    (count == n_unique). This requires only one offset_times call per series
    instead of per row, and avoids the window function entirely.

    Args:
        df: Input DataFrame (pandas or polars)
        id_col: Name of the ID column
        time_col: Name of the timestamp column
        freq: Frequency specification. For pandas DataFrames use pandas offset
            strings (e.g. 'D', 'h'). For polars DataFrames use polars duration
            strings (e.g. '1d', '1h'). Pass an integer for integer time columns.

    Returns:
        Tuple of (has_issues, bad_df):
            - has_issues: False if no gaps or duplicates found, True otherwise
            - bad_df: DataFrame with id_col for affected series (empty if False)
    """
    if df.shape[0] == 0:
        return (False, df[[id_col]].head(0))

    if isinstance(df, pd.DataFrame):
        fast = _sorted_pandas_continuity(df, id_col, time_col, freq)
        if fast is not None:
            return fast

    nw_df = nw.from_native(df, eager_only=True)

    stats = nw_df.group_by(id_col).agg(
        [
            nw.col(time_col).min().alias("_min"),
            nw.col(time_col).max().alias("_max"),
            nw.col(time_col).count().alias("_count"),
            nw.col(time_col).n_unique().alias("_n_unique"),
        ]
    )

    # offset_times accepts a native numpy array (pandas) or a native Series (polars);
    # `.to_native()` yields the right type per backend without an explicit branch
    n_steps = (stats["_n_unique"] - 1).to_native()

    expected_max_native = offset_times(stats["_min"].to_native(), freq, n_steps)
    expected_max_nw = nw.from_native(expected_max_native, series_only=True).alias(
        "_expected_max"
    )

    stats = stats.with_columns(expected_max_nw)

    bad = stats.filter(
        (nw.col("_n_unique") != nw.col("_count"))  # duplicates
        | (nw.col("_max") != nw.col("_expected_max"))  # gaps
    ).select([id_col])

    bad_native = nw.to_native(bad)
    if bad.shape[0] > 0:
        return (True, bad_native)
    return (False, bad_native)


def validate_update_df(
    df: DFType,
    id_col: str,
    time_col: str,
    uids,
    last_dates,
    freq: Union[str, int],
) -> None:
    """Validate that new data is continuous with existing series.

    Checks that every series starts at last_date + freq and contains no internal
    gaps or duplicate timestamps. Raises ValueError on the first violation found.

    Args:
        df: New observations DataFrame (pandas or polars)
        id_col: Name of the ID column
        time_col: Name of the timestamp column
        uids: Known series identifiers (pd.Index or polars Series), parallel to last_dates
        last_dates: Last known timestamp per series (pd.Index or polars Series)
        freq: Frequency specification. For pandas DataFrames use pandas offset
            strings (e.g. 'D', 'h'). For polars DataFrames use polars duration
            strings (e.g. '1d', '1h'). Pass an integer for integer time columns.

    Raises:
        ValueError: If any series has an invalid start date or internal gaps/duplicates.
    """
    # build the frame from the native series so dtypes survive (categorical ids,
    # nanosecond-precision timestamps); a python-list round-trip would lose both
    uids_nw = nw.from_native(_index_to_series(uids), series_only=True).alias(id_col)
    last_nw = nw.from_native(_index_to_series(last_dates), series_only=True).alias(
        "_last"
    )
    last_dates_df = uids_nw.to_frame().with_columns(last_nw).to_native()

    has_issues, bad = validate_update_start_dates(
        df, id_col, time_col, last_dates_df, freq
    )
    if has_issues:
        bad_ids = nw.from_native(bad, eager_only=True)[id_col].to_list()
        raise ValueError(
            "Series have invalid start dates. "
            f"Expected start at last_date + freq for: {bad_ids}."
        )

    has_issues, bad = validate_continuity(df, id_col, time_col, freq)
    if has_issues:
        bad_ids = reprlib.repr(nw.from_native(bad, eager_only=True)[id_col].to_list())
        raise ValueError(
            f"Series contain missing or duplicate timestamps with the specified freq {freq}\n"
            f"Affected series: {bad_ids}\n"
            f"Consider using the fill_gaps parameter or preprocessing your data."
        )


def validate_df(
    df: DFType,
    id_col: str,
    time_col: str,
    freq: Union[str, int],
) -> None:
    """Run data quality validations and raise if problems are found.

    Checks for gaps or duplicate timestamps using a fast consecutive-comparison
    approach. Raises ValueError if problems are found.

    Args:
        df: Input DataFrame (pandas or polars)
        id_col: Name of the ID column
        time_col: Name of the timestamp column
        freq: Frequency specification. For pandas DataFrames use pandas offset
            strings (e.g. 'D', 'h'). For polars DataFrames use polars duration
            strings (e.g. '1d', '1h'). Pass an integer for integer time columns.
    """
    has_issues, bad = validate_continuity(df, id_col, time_col, freq)
    if has_issues:
        bad_ids = reprlib.repr(nw.from_native(bad, eager_only=True)[id_col].to_list())
        raise ValueError(
            f"Series contain missing or duplicate timestamps with the specified freq {freq}\n"
            f"Affected series: {bad_ids}\n"
            f"Consider using the fill_gaps parameter or preprocessing your data."
        )
