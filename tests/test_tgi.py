"""TGI metric tests against hand calculations."""
import math

import numpy as np
import pytest

from tgi import doubling_time, specific_growth_rate, tgi_from_changes


def test_tgi_hand_calculation():
    # control grows 100->900 (ΔC=800); treated 100->300 (ΔT=200) => TGI 75%
    res = tgi_from_changes(100, 900, 100, 300)
    assert math.isclose(res.tgi_percent, 75.0)
    assert math.isclose(res.t_over_c_percent, 25.0)


def test_complete_stasis_is_100_percent():
    res = tgi_from_changes(100, 900, 200, 200)   # no net treated growth
    assert math.isclose(res.tgi_percent, 100.0)


def test_net_regression_exceeds_100_percent():
    res = tgi_from_changes(100, 900, 300, 150)   # treated shrinks
    assert res.tgi_percent > 100.0


def test_specific_growth_rate_recovers_exponent():
    t = np.array([0, 4, 8, 12], dtype=float)
    v = 120.0 * np.exp(0.15 * t)
    assert math.isclose(specific_growth_rate(t, v), 0.15, rel_tol=1e-9)
    assert math.isclose(doubling_time(0.15), math.log(2) / 0.15, rel_tol=1e-12)


def test_zero_control_growth_raises():
    with pytest.raises(ValueError):
        tgi_from_changes(100, 100, 100, 80)
