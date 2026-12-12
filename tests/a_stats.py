import pytest

from ParchiAi.stats import (
    bootstrap_mean_interval,
    mcnemar_exact,
    paired_bootstrap_difference,
    wilson_interval,
)


def test_wilson_interval_matches_hand_calculated_small_sample():
    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(0.236593, abs=1e-6)
    assert high == pytest.approx(0.763407, abs=1e-6)
    assert wilson_interval(0, 0) is None


def test_bootstrap_constant_values_have_zero_width_interval():
    assert bootstrap_mean_interval([3, 3, 3], seed=1) == (3.0, 3.0)


def test_paired_bootstrap_uses_matched_differences_and_fixed_seed():
    first = paired_bootstrap_difference([0, 1], [1, 1], resamples=10_000, seed=7)
    second = paired_bootstrap_difference([0, 1], [1, 1], resamples=10_000, seed=7)
    assert first == second
    assert first[0] == pytest.approx(0.5)
    assert first[1] == pytest.approx((0.0, 1.0))
    with pytest.raises(ValueError, match="identical lengths"):
        paired_bootstrap_difference([1], [1, 0])


def test_mcnemar_exact_matches_hand_checked_binomial_cases():
    assert mcnemar_exact([False] * 5, [True] * 5) == pytest.approx(0.0625)
    assert mcnemar_exact([True, False], [True, False]) == 1.0
