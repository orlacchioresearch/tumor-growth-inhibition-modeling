"""Tumor-growth models and fitting (NumPy only).

Three growth laws commonly used for xenograft tumor-volume data:

* **Exponential**  V(t) = V0 * exp(k t)                     (fit log-linearly)
* **Gompertz**     V(t) = V0 * exp((a/b) * (1 - exp(-b t))) (decelerating growth)
* **Logistic**     V(t) = K / (1 + ((K - V0)/V0) exp(-r t)) (carrying capacity K)

The exponential fit is an exact log-linear regression; the Gompertz and logistic
fits use the Levenberg-Marquardt routine in ``least_squares`` (no SciPy).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Sequence

import numpy as np

try:
    from .least_squares import lm_fit
except ImportError:
    from least_squares import lm_fit


@dataclass(frozen=True)
class GrowthFit:
    model: str
    params: Dict[str, float]
    r_squared: float

    @property
    def growth_rate(self) -> float:
        """Initial specific growth rate (per day)."""
        return {"exponential": self.params.get("k"),
                "gompertz": self.params.get("a"),
                "logistic": self.params.get("r")}[self.model]

    @property
    def doubling_time(self) -> float:
        g = self.growth_rate
        return float(np.log(2) / g) if g and g > 0 else float("nan")


def exponential(t, v0, k):
    return v0 * np.exp(k * np.asarray(t, dtype=float))


def gompertz(t, v0, a, b):
    t = np.asarray(t, dtype=float)
    return v0 * np.exp((a / b) * (1.0 - np.exp(-b * t)))


def logistic(t, v0, k_cap, r):
    t = np.asarray(t, dtype=float)
    return k_cap / (1.0 + ((k_cap - v0) / v0) * np.exp(-r * t))


def _r2(y, pred):
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def fit_exponential(t, volume) -> GrowthFit:
    t = np.asarray(t, dtype=float)
    v = np.asarray(volume, dtype=float)
    if np.any(v <= 0):
        raise ValueError("volumes must be positive for an exponential (log) fit.")
    slope, intercept = np.polyfit(t, np.log(v), 1)
    v0, k = float(np.exp(intercept)), float(slope)
    r2 = _r2(np.log(v), slope * t + intercept)   # R^2 on the log scale
    return GrowthFit("exponential", {"v0": v0, "k": k}, r2)


def fit_gompertz(t, volume) -> GrowthFit:
    t = np.asarray(t, dtype=float)
    v = np.asarray(volume, dtype=float)
    v0_0 = float(v[np.argmin(t)])
    a0 = max(float(np.polyfit(t, np.log(np.clip(v, 1e-9, None)), 1)[0]), 1e-3)
    fit = lm_fit(lambda tt, p: gompertz(tt, abs(p[0]), abs(p[1]), abs(p[2])),
                 t, v, [v0_0, a0, 0.05])
    v0, a, b = np.abs(fit.params)
    return GrowthFit("gompertz", {"v0": float(v0), "a": float(a), "b": float(b)},
                     _r2(v, gompertz(t, v0, a, b)))


def fit_logistic(t, volume) -> GrowthFit:
    t = np.asarray(t, dtype=float)
    v = np.asarray(volume, dtype=float)
    v0_0 = float(v[np.argmin(t)])
    k0 = max(float(v.max()) * 1.5, v0_0 * 2)
    r0 = max(float(np.polyfit(t, np.log(np.clip(v, 1e-9, None)), 1)[0]), 1e-3)
    fit = lm_fit(lambda tt, p: logistic(tt, abs(p[0]), abs(p[1]), abs(p[2])),
                 t, v, [v0_0, k0, r0])
    v0, k_cap, r = np.abs(fit.params)
    return GrowthFit("logistic", {"v0": float(v0), "k_cap": float(k_cap), "r": float(r)},
                     _r2(v, logistic(t, v0, k_cap, r)))
