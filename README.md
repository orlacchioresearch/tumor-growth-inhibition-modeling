# Tumor Growth Inhibition Modeling

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](#)
[![Deps](https://img.shields.io/badge/deps-numpy%20%7C%20pandas%20%7C%20matplotlib-informational)](#)
[![Tests](https://github.com/orlacchioresearch/tumor-growth-inhibition-modeling/actions/workflows/tests.yml/badge.svg)](https://github.com/orlacchioresearch/tumor-growth-inhibition-modeling/actions/workflows/tests.yml)

Growth-curve modeling and tumor growth inhibition (TGI) analysis for preclinical
xenograft efficacy studies — exponential, Gompertz, and logistic growth laws,
TGI% / %T/C, and a per-animal growth-rate comparison, on synthetic data.

> **Scope.** All data is synthetic and clearly labelled as such. A portfolio /
> demonstration project, **not** a validated efficacy-analysis package. A real
> study would use a mixed-effects model of (log) volume over time and pre-specify
> the analysis; that nuance is deliberately kept light here.

## What it does

**Growth models (`src/growth_models.py`)** Fits exponential (exact log-linear), **Gompertz**, and **logistic** growth to
tumor-volume vs. time, reporting the specific growth rate and doubling time.
Nonlinear fits use a Levenberg-Marquardt routine in `src/least_squares.py`
(no SciPy).

**TGI metrics (`src/tgi.py`)** Baseline-anchored **TGI%** = `(1 − ΔT/ΔC)·100` and the complementary **%T/C**
from group mean volume changes; complete stasis scores 100%, net regression
> 100%.

**Group comparison (`src/stats_tests.py`)** Welch's t-test on per-animal growth rates, with a from-scratch Student-t
p-value (regularized incomplete beta).

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python data/generate_xenograft_data.py    # (re)build the synthetic dataset
python -m src.tgi_analysis                 # or: python src/tgi_analysis.py
                                           # -> results/ + figures/

pip install -r requirements-dev.txt && python -m pytest -q   # run the tests
```

## Example results (bundled synthetic data)

A two-arm xenograft study (10 animals/arm, 3 weeks) generated with control vs.
treatment growth rates of 0.13 and 0.055 /day:

| Arm       | Growth rate (/day) | Doubling time | R² |
| --------- | ------------------ | ------------- | ---- |
| control   | 0.147              | 4.7 days      | 0.999 |
| treatment | 0.063              | 11.0 days     | 0.998 |

**TGI at day 21 ≈ 87%** (ΔC ≈ 3270, ΔT ≈ 420 mm³). Per-animal growth rates differ
strongly between arms (Welch t = 8.4, p ≈ 2 × 10⁻⁶).

## Figures

![Tumor growth curves by arm](figures/tumor_growth_curves.png)

## Repository structure

```text
├── README.md
├── requirements.txt / requirements-dev.txt   <- pinned dependencies
├── data/
│   ├── xenograft_tumor_volumes.csv            <- 20-animal, two-arm dataset
│   └── generate_xenograft_data.py             <- deterministic data generator
├── src/
│   ├── growth_models.py                       <- exponential / Gompertz / logistic
│   ├── tgi.py                                  <- TGI% / %T/C, growth rate
│   ├── stats_tests.py                          <- Welch t-test (no SciPy)
│   ├── least_squares.py                        <- Levenberg-Marquardt
│   └── tgi_analysis.py                         <- end-to-end pipeline + main()
├── tests/                                      <- pytest unit + integration tests
├── figures/                                    <- generated growth curves
└── results/                                    <- generated fit / TGI tables
```

## Notes & limitations

- TGI% is baseline-anchored on group means; report it with a measure of spread
  and, ideally, a model-based comparison rather than a single endpoint number.
- The growth-rate comparison treats each animal's fitted rate as one observation
  (a simple summary-statistic approach); a mixed-effects model uses all timepoints
  jointly and is the rigorous choice.
- Exponential growth is only realistic over the measured window; Gompertz/logistic
  capture deceleration as tumors approach a plateau.
