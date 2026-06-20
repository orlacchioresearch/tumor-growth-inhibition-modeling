"""Deterministically generate the synthetic xenograft tumor-volume dataset.

Two arms (vehicle control vs. treatment) measured over three weeks. Each animal
grows roughly exponentially with a per-animal growth rate drawn around the arm
mean, plus proportional measurement noise. Re-running reproduces the CSV exactly.

True arm growth rates (per day):  control k ≈ 0.130, treatment k ≈ 0.055
(=> a strong but not complete inhibition; expected TGI ≈ 80-90%).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20260620
N_PER_ARM = 10
DAYS = np.array([0, 3, 6, 9, 12, 15, 18, 21], dtype=float)
V0_MEAN, V0_SD = 150.0, 22.0
K_CONTROL, K_TREAT = 0.130, 0.055
K_REL_SD = 0.18


def generate() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    aid = 1
    for arm, k_mean in (("control", K_CONTROL), ("treatment", K_TREAT)):
        for _ in range(N_PER_ARM):
            v0 = max(rng.normal(V0_MEAN, V0_SD), 60.0)
            k = rng.normal(k_mean, k_mean * K_REL_SD)
            ident = f"{arm[:1].upper()}{aid:02d}"
            for d in DAYS:
                v = v0 * np.exp(k * d) * rng.normal(1.0, 0.08)
                rows.append({"animal_id": ident, "arm": arm, "day": int(d),
                             "tumor_volume_mm3": round(max(v, 1.0), 1)})
            aid += 1
    return pd.DataFrame(rows)


def main() -> None:
    out = Path(__file__).resolve().parent / "xenograft_tumor_volumes.csv"
    df = generate()
    df.to_csv(out, index=False)
    print(f"Wrote {out}: {df['animal_id'].nunique()} animals, {len(df)} measurements.")


if __name__ == "__main__":
    main()
