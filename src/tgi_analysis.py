"""End-to-end tumor-growth-inhibition analysis of the synthetic xenograft data.

Fits exponential growth per arm, computes per-animal growth rates and TGI% at
the final day, compares arm growth rates with Welch's t-test, and plots the
mean (+/- SEM) growth curves.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    from .growth_models import fit_exponential
    from .tgi import tgi_from_changes, specific_growth_rate, doubling_time
    from .stats_tests import welch_t_test
except ImportError:
    from growth_models import fit_exponential
    from tgi import tgi_from_changes, specific_growth_rate, doubling_time
    from stats_tests import welch_t_test

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "xenograft_tumor_volumes.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
ARM_COLORS = {"control": "#444444", "treatment": "#C0392B"}


def per_animal_growth_rates(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (arm, aid), sub in df.groupby(["arm", "animal_id"]):
        sub = sub.sort_values("day")
        k = specific_growth_rate(sub["day"], sub["tumor_volume_mm3"])
        rows.append({"arm": arm, "animal_id": aid, "growth_rate": k,
                     "doubling_time_days": doubling_time(k)})
    return pd.DataFrame(rows)


def plot_growth(df: pd.DataFrame, output: Path) -> None:
    plt.figure(figsize=(8, 6))
    for arm, sub in df.groupby("arm"):
        g = sub.groupby("day")["tumor_volume_mm3"]
        mean, sem = g.mean(), g.std(ddof=1) / np.sqrt(g.count())
        plt.errorbar(mean.index, mean.values, yerr=sem.values, marker="o",
                     capsize=3, color=ARM_COLORS.get(arm), label=arm)
    plt.xlabel("Day")
    plt.ylabel("Tumor volume (mm³, mean ± SEM)")
    plt.title("Xenograft tumor growth by arm (synthetic data)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=200)
    plt.close()
    logger.info("Saved growth figure to %s", output)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    df = pd.read_csv(DATA)
    day0, day_last = df["day"].min(), df["day"].max()

    # Per-arm mean profile + exponential fit.
    arm_rows = []
    means = {}
    for arm, sub in df.groupby("arm"):
        prof = sub.groupby("day")["tumor_volume_mm3"].mean()
        means[arm] = prof
        fit = fit_exponential(prof.index.to_numpy(float), prof.to_numpy(float))
        arm_rows.append({"arm": arm, "v0_mm3": round(fit.params["v0"], 1),
                         "growth_rate_per_day": round(fit.params["k"], 4),
                         "doubling_time_days": round(fit.doubling_time, 2),
                         "r_squared": round(fit.r_squared, 4)})
    pd.DataFrame(arm_rows).to_csv(RESULTS / "arm_growth_fits.csv", index=False)

    # TGI% from baseline-anchored group mean changes.
    tgi = tgi_from_changes(means["control"][day0], means["control"][day_last],
                           means["treatment"][day0], means["treatment"][day_last])
    pd.DataFrame([{"baseline_day": day0, "final_day": day_last,
                   "delta_control_mm3": round(tgi.delta_control, 1),
                   "delta_treated_mm3": round(tgi.delta_treated, 1),
                   "TGI_percent": round(tgi.tgi_percent, 1),
                   "T_over_C_percent": round(tgi.t_over_c_percent, 1)}]
                 ).to_csv(RESULTS / "tgi_summary.csv", index=False)

    # Compare per-animal growth rates between arms.
    rates = per_animal_growth_rates(df)
    rates.to_csv(RESULTS / "per_animal_growth_rates.csv", index=False)
    c = rates.loc[rates.arm == "control", "growth_rate"]
    t = rates.loc[rates.arm == "treatment", "growth_rate"]
    tstat, dfree, p = welch_t_test(c, t)

    plot_growth(df, FIGURES / "tumor_growth_curves.png")

    print("\n=== Arm exponential fits ===")
    print(pd.DataFrame(arm_rows).to_string(index=False))
    print(f"\nTGI% at day {day_last} = {tgi.tgi_percent:.1f}% "
          f"(ΔC={tgi.delta_control:.0f}, ΔT={tgi.delta_treated:.0f} mm³)")
    print(f"Growth-rate comparison (Welch): t={tstat:.2f}, df={dfree:.1f}, p={p:.4g}")


if __name__ == "__main__":
    main()
