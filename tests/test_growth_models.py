"""Growth-model tests: exact exponential recovery, Gompertz/logistic fits."""
import math

import numpy as np

from growth_models import (fit_exponential, fit_gompertz, fit_logistic,
                           gompertz, logistic)


def test_exponential_recovers_parameters_exactly():
    t = np.array([0, 3, 6, 9, 12, 15], dtype=float)
    v = 200.0 * np.exp(0.1 * t)
    fit = fit_exponential(t, v)
    assert math.isclose(fit.params["v0"], 200.0, rel_tol=1e-9)
    assert math.isclose(fit.params["k"], 0.1, rel_tol=1e-9)
    assert fit.r_squared > 0.999999


def test_doubling_time_matches_growth_rate():
    fit = fit_exponential([0, 2, 4, 6], 100.0 * np.exp(0.2 * np.array([0, 2, 4, 6])))
    assert math.isclose(fit.doubling_time, math.log(2) / 0.2, rel_tol=1e-9)


def test_gompertz_fit_recovers_known_parameters():
    t = np.array([0, 3, 6, 9, 12, 15, 18, 21, 24], dtype=float)
    v = gompertz(t, v0=150.0, a=0.22, b=0.08)
    fit = fit_gompertz(t, v)
    assert math.isclose(fit.params["v0"], 150.0, rel_tol=0.05)
    assert math.isclose(fit.params["a"], 0.22, rel_tol=0.08)
    assert fit.r_squared > 0.999


def test_logistic_fit_recovers_known_parameters():
    t = np.array([0, 3, 6, 9, 12, 15, 18, 21, 25, 30], dtype=float)
    v = logistic(t, v0=100.0, k_cap=2000.0, r=0.3)
    fit = fit_logistic(t, v)
    assert math.isclose(fit.params["k_cap"], 2000.0, rel_tol=0.05)
    assert math.isclose(fit.params["r"], 0.3, rel_tol=0.05)
    assert fit.r_squared > 0.999
