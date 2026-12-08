import numpy as np
import pytest

from analysis import stats


def test_fully_separated_arms_of_five_get_the_smallest_exact_p_value():
    diff, p = stats.permutation_test([5, 6, 7, 8, 9], [0, 1, 2, 3, 4])
    assert diff == 5 and p == pytest.approx(2 / 252)


def test_identical_arms_are_not_different():
    assert stats.permutation_test([1, 2, 3], [1, 2, 3]) == (0.0, 1.0)


def test_holm_scales_the_ordered_p_values_and_keeps_them_monotone():
    adjusted = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_the_bootstrap_interval_covers_a_clear_difference():
    low, high = stats.bootstrap_difference([5, 6, 7, 8, 9], [0, 1, 2, 3, 4])
    assert 2 < low < 5 < high < 8


def test_the_slope_skips_missing_beliefs_and_is_zero_without_two():
    assert stats.slope([0.2, 0.4, 0.6, 0.8], [0.2, 0.4, np.nan, 0.8]) == pytest.approx(1.0)
    assert stats.slope([0.2, 0.4, 0.6, 0.8], [np.nan, 0.4, np.nan, np.nan]) == 0.0
