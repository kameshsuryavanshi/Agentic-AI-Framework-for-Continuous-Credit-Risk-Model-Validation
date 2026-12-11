import numpy as np
import pandas as pd

from models.validation import ValidationEngine


def test_psi_identical_vs_shifted():
    validator = ValidationEngine()
    rng = np.random.default_rng(42)
    baseline = rng.normal(loc=50, scale=10, size=2000)
    same = rng.normal(loc=50, scale=10, size=2000)
    shifted = rng.normal(loc=75, scale=10, size=2000)

    psi_same = validator.calculate_psi(baseline, same)
    psi_shifted = validator.calculate_psi(baseline, shifted)

    assert psi_same < 0.05
    assert psi_shifted > 0.2


def test_drift_analysis_detects_shift():
    validator = ValidationEngine()
    rng = np.random.default_rng(7)
    n = 500
    df_stage1 = pd.DataFrame({
        "stage": np.ones(n, dtype=int),
        "annual_inc": rng.normal(70000, 10000, n),
        "loan_amnt": rng.normal(12000, 3000, n),
        "dti": rng.normal(15, 4, n),
        "revol_util": rng.normal(40, 10, n),
        "pd_score": rng.uniform(0.02, 0.15, n),
    })
    df_stage2 = pd.DataFrame({
        "stage": np.full(n, 2, dtype=int),
        "annual_inc": rng.normal(70000, 10000, n),
        "loan_amnt": rng.normal(12000, 3000, n),
        "dti": rng.normal(35, 5, n),  # heavy shift
        "revol_util": rng.normal(40, 10, n),
        "pd_score": rng.uniform(0.25, 0.60, n),  # heavy shift
    })
    df = pd.concat([df_stage1, df_stage2], ignore_index=True)
    drift = validator.drift_analysis(df)

    assert drift["dti"]["drift_detected"] == True
    assert drift["pd_score"]["drift_detected"] == True
    assert drift["annual_inc"]["drift_detected"] == False
