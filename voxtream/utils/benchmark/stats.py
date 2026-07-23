"""Distribution statistics helpers for benchmark reporting."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from voxtream.utils.benchmark.schema import DistributionStats

_NSEC_PER_MSEC = 1_000_000


def distribution_stats_ns(samples_ns: list[int]) -> DistributionStats:
    """Compute millisecond distribution stats from nanosecond samples."""
    if not samples_ns:
        return DistributionStats(
            count=0,
            mean_ms=0.0,
            median_ms=0.0,
            p90_ms=0.0,
            p95_ms=0.0,
            p99_ms=0.0,
            max_ms=0.0,
            min_ms=0.0,
            std_ms=0.0,
        )
    arr = np.asarray(samples_ns, dtype=np.float64) / _NSEC_PER_MSEC
    return DistributionStats(
        count=int(arr.size),
        mean_ms=float(np.mean(arr)),
        median_ms=float(np.percentile(arr, 50)),
        p90_ms=float(np.percentile(arr, 90)),
        p95_ms=float(np.percentile(arr, 95)),
        p99_ms=float(np.percentile(arr, 99)),
        max_ms=float(np.max(arr)),
        min_ms=float(np.min(arr)),
        std_ms=float(np.std(arr)),
    )


def distribution_stats_ms(samples_ms: list[float]) -> DistributionStats:
    """Compute distribution stats from millisecond samples."""
    return distribution_stats_ns([int(s * _NSEC_PER_MSEC) for s in samples_ms])


def aggregate_stats(per_case: list[DistributionStats]) -> DistributionStats:
    """We cannot merge raw samples from pre-computed stats, so we produce
    a summary that is meaningful across cases: weighted-by-count mean,
    max-of-max, min-of-min. This is approximate but sufficient for
    cross-case overview.
    """
    if not per_case:
        return distribution_stats_ns([])
    total_count = sum(s.count for s in per_case)
    if total_count == 0:
        return distribution_stats_ns([])
    weighted_mean = sum(s.mean_ms * s.count for s in per_case) / total_count
    return DistributionStats(
        count=total_count,
        mean_ms=weighted_mean,
        median_ms=float(np.median([s.median_ms for s in per_case])),
        p90_ms=float(np.percentile([s.p90_ms for s in per_case], 90))
        if len(per_case) > 1
        else per_case[0].p90_ms,
        p95_ms=float(np.percentile([s.p95_ms for s in per_case], 95))
        if len(per_case) > 1
        else per_case[0].p95_ms,
        p99_ms=float(np.percentile([s.p99_ms for s in per_case], 99))
        if len(per_case) > 1
        else per_case[0].p99_ms,
        max_ms=max(s.max_ms for s in per_case),
        min_ms=min(s.min_ms for s in per_case),
        std_ms=float(np.std([s.std_ms for s in per_case])),
    )


def stats_to_dict(stats: DistributionStats) -> dict:
    return asdict(stats)
