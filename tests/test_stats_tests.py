"""Welch t-test and Student-t p-value against reference values."""
import math

import pytest

from stats_tests import t_two_sided_pvalue, welch_t_test


def test_t_pvalue_reference_values():
    # P(|T_10| > 2) ≈ 0.0734 ; P(|T_20| > 2.086) ≈ 0.05
    assert math.isclose(t_two_sided_pvalue(2.0, 10), 0.0734, abs_tol=2e-3)
    assert math.isclose(t_two_sided_pvalue(2.086, 20), 0.05, abs_tol=2e-3)


def test_t_zero_gives_p_one():
    assert t_two_sided_pvalue(0.0, 5) == 1.0


def test_identical_groups_give_zero_t():
    t, df, p = welch_t_test([3, 5, 7, 9], [3, 5, 7, 9])
    assert math.isclose(t, 0.0)
    assert math.isclose(p, 1.0)


def test_separated_groups_are_significant():
    t, df, p = welch_t_test([1, 2, 3, 4, 5], [11, 12, 13, 14, 15])
    assert abs(t) > 5
    assert p < 0.001


def test_requires_two_observations_per_group():
    with pytest.raises(ValueError):
        welch_t_test([1.0], [2.0, 3.0])
