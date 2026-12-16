"""Compare two `perf_baseline.py` result files and gate on regressions.

    python tests/perf_compare.py <base.json> <pr.json>

Writes a markdown table to stdout, and appends it to $GITHUB_STEP_SUMMARY when
set. Exits 1 if a phase got slower or used more memory than the base by more
than PCT_THRESHOLD, ignoring changes too small to tell apart from noise.
"""

import json
import os
import statistics
import sys

PCT_THRESHOLD = 5.0
MIN_DELTA = {"seconds": 0.05, "growth_mb": 5.0}
# the fastest time is the least disturbed by the runner; peak memory has rare
# outliers in both directions, which the median ignores
SUMMARY = {"seconds": min, "growth_mb": statistics.median}


def _rows(base, pr):
    for name, phases in pr["configs"].items():
        for phase, metrics in phases.items():
            old_metrics = base["configs"][name][phase]
            cells, flagged = [], False
            for metric, new_samples in metrics.items():
                old = SUMMARY[metric](old_metrics[metric])
                new = SUMMARY[metric](new_samples)
                pct = 100 * (new - old) / old if old else float(new > old) * 100
                over = pct > PCT_THRESHOLD and new - old > MIN_DELTA[metric]
                flagged |= over
                cells.append(f"{old:g} → {new:g} ({pct:+.1f}%){' ⚠️' if over else ''}")
            yield f"| `{name}` | {phase} | {' | '.join(cells)} |", flagged


def report(base, pr):
    rows = list(_rows(base, pr))
    out = [
        "## fit / predict / cross_validation benchmark",
        f"{pr['n_series']:,} series, {pr['repeats']} repeats per run. Fastest time "
        "and median memory of all runs, both sides measured on this runner.",
        "",
        f"base: `{base['mlforecast']}`, PR: `{pr['mlforecast']}`",
        "",
        "| config | phase | time (s) | peak RSS growth (MB) |",
        "|---|---|--:|--:|",
        *(row for row, _ in rows),
        "",
        f"⚠️ marks a regression over {PCT_THRESHOLD:g}% "
        f"(and over {MIN_DELTA['seconds']:g} s or {MIN_DELTA['growth_mb']:g} MB).",
    ]
    return "\n".join(out), any(flagged for _, flagged in rows)


def main():
    if len(sys.argv) != 3:
        sys.exit(f"usage: {sys.argv[0]} <base.json> <pr.json>")
    with open(sys.argv[1]) as f:
        base = json.load(f)
    with open(sys.argv[2]) as f:
        pr = json.load(f)
    if (base["n_series"], base["repeats"]) != (pr["n_series"], pr["repeats"]):
        sys.exit("the two files are from runs of different sizes")
    if base["mlforecast"] == pr["mlforecast"]:
        sys.exit(f"both sides imported mlforecast from {pr['mlforecast']}")
    text, regressed = report(base, pr)
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write(text + "\n")
    sys.exit(1 if regressed else 0)


if __name__ == "__main__":
    main()
