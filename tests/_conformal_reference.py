# Per-series scale estimates as computed before the 2026-06-11 vectorization,
# the equivalence oracle of tests/test_conformal_perf_equiv.py. DO NOT EDIT.

import warnings
from typing import Dict

import numpy as np
import utilsforecast.processing as ufp
from utilsforecast.compat import DFType


def _compute_series_scales(
    df: DFType,
    id_col: str,
    time_col: str,
    target_col: str,
    method: str,
    floor_factor: float = 1e-3,
) -> Dict:
    """Compute per-series scale estimates on first differences for trend invariance.

    Uses MAD(Δy) or std(Δy). A data-relative floor (floor_factor × global median)
    with an absolute backstop of 1e-8 prevents zero-scale collapse for flat or very
    short series.
    """
    raw: Dict = {}
    unique_ids = np.unique(df[id_col].to_numpy())
    for uid in unique_ids:
        mask = ufp.is_in(df[id_col], [uid])
        sub = ufp.filter_with_mask(df, mask)
        t_arr = sub[time_col].to_numpy()
        y_arr = sub[target_col].to_numpy().astype(float)
        sort_idx = np.argsort(t_arr, kind="stable")
        y = y_arr[sort_idx]
        if len(y) < 2:
            raw[uid] = float(np.fabs(y).mean()) if len(y) > 0 else 1.0
            continue
        dy = np.diff(y)
        if method == "mad":
            raw[uid] = float(np.median(np.abs(dy - np.median(dy))))
        else:  # "std"
            raw[uid] = float(np.std(dy, ddof=1) if len(dy) > 1 else np.fabs(dy[0]))

    vals = np.array(list(raw.values()), dtype=float)
    global_median = float(np.median(vals)) if len(vals) > 0 else 1.0
    floor = max(floor_factor * global_median, 1e-8)
    floored: Dict = {}
    for uid, v in raw.items():
        effective = max(v, floor)
        if effective > v:
            warnings.warn(
                f"Series '{uid}' has near-zero scale estimate ({v:.2e}); "
                f"applying floor {floor:.2e}. Check for flat or constant series.",
                UserWarning,
                stacklevel=4,
            )
        floored[uid] = effective
    return floored
