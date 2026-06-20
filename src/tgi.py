"""Tumor growth inhibition (TGI) summary metrics.

Definitions used here (baseline-anchored, the common preclinical convention):

    Delta_C = mean control volume change   (final - baseline)
    Delta_T = mean treated volume change   (final - baseline)

    TGI%  = (1 - Delta_T / Delta_C) * 100      (100% = complete stasis vs control)
    %T/C  = (Delta_T / Delta_C) * 100          (the complement on the change scale)

A negative Delta_T (net regression) gives TGI% > 100%. Specific growth rate and
doubling time come from the exponential fits in ``growth_models``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TGIResult:
    delta_control: float
    delta_treated: float
    tgi_percent: float
    t_over_c_percent: float


def tgi_from_changes(control_baseline: float, control_final: float,
                     treated_baseline: float, treated_final: float) -> TGIResult:
    """TGI% and %T/C from baseline and final mean volumes."""
    delta_c = control_final - control_baseline
    delta_t = treated_final - treated_baseline
    if delta_c == 0:
        raise ValueError("control group shows no net growth; TGI is undefined.")
    t_over_c = delta_t / delta_c * 100.0
    return TGIResult(delta_control=delta_c, delta_treated=delta_t,
                     tgi_percent=100.0 - t_over_c, t_over_c_percent=t_over_c)


def specific_growth_rate(time, volume) -> float:
    """Specific growth rate (per unit time) from a log-linear regression."""
    t = np.asarray(time, dtype=float)
    v = np.asarray(volume, dtype=float)
    if np.any(v <= 0):
        raise ValueError("volumes must be positive.")
    return float(np.polyfit(t, np.log(v), 1)[0])


def doubling_time(growth_rate: float) -> float:
    return float(np.log(2) / growth_rate) if growth_rate > 0 else float("nan")
