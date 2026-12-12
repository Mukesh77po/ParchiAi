"""Small-sample confidence intervals and paired tests for evaluation reports."""
from __future__ import annotations

import math
import random
from collections.abc import Iterable

Z_95 = 1.959963984540054
DEFAULT_RESAMPLES = 10_000
DEFAULT_SEED = 2026


def wilson_interval(successes: int, total: int, *, z: float = Z_95) -> tuple[float, float] | None:
    """Wilson score interval for a binomial proportion; None when total is zero."""
    if total < 0 or successes < 0 or successes > total:
        raise ValueError("require 0 <= successes <= total")
    if total == 0:
        return None
    proportion = successes / total
    z2 = z * z
    denominator = 1 + z2 / total
    center = (proportion + z2 / (2 * total)) / denominator
    radius = z * math.sqrt(
        proportion * (1 - proportion) / total + z2 / (4 * total * total)
    ) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def _percentile(sorted_values: list[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("percentile requires at least one value")
    position = (len(sorted_values) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1 - fraction) + sorted_values[upper] * fraction


def bootstrap_mean_interval(
    values: Iterable[float],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = 0.95,
) -> tuple[float, float] | None:
    """Percentile bootstrap CI for a sample mean."""
    sample = [float(value) for value in values]
    if not sample:
        return None
    if resamples < 1 or not 0 < confidence < 1:
        raise ValueError("resamples must be positive and confidence between 0 and 1")
    rng = random.Random(seed)
    n = len(sample)
    means = [
        sum(sample[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(resamples)
    ]
    means.sort()
    tail = (1 - confidence) / 2
    return _percentile(means, tail), _percentile(means, 1 - tail)


def paired_bootstrap_difference(
    baseline: Iterable[float],
    comparison: Iterable[float],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = 0.95,
) -> tuple[float, tuple[float, float]] | None:
    """Bootstrap paired mean difference (comparison minus baseline)."""
    left, right = [float(value) for value in baseline], [float(value) for value in comparison]
    if len(left) != len(right):
        raise ValueError("paired samples must have identical lengths")
    if not left:
        return None
    differences = [r - l for l, r in zip(left, right)]
    interval = bootstrap_mean_interval(
        differences, resamples=resamples, seed=seed, confidence=confidence
    )
    assert interval is not None
    return sum(differences) / len(differences), interval


def mcnemar_exact(
    baseline_correct: Iterable[bool],
    comparison_correct: Iterable[bool],
) -> float:
    """Two-sided exact McNemar p-value using the conditional binomial test."""
    left, right = list(baseline_correct), list(comparison_correct)
    if len(left) != len(right):
        raise ValueError("paired outcomes must have identical lengths")
    improved = sum(not a and b for a, b in zip(left, right))
    regressed = sum(a and not b for a, b in zip(left, right))
    discordant = improved + regressed
    if discordant == 0:
        return 1.0
    tail_count = min(improved, regressed)
    lower_tail = sum(math.comb(discordant, k) for k in range(tail_count + 1))
    return min(1.0, 2 * lower_tail / (2**discordant))
