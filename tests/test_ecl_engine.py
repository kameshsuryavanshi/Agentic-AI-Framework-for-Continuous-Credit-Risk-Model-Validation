import pandas as pd
import pytest

from models.ecl_engine import IFRS9Engine


def test_assign_stage_rules():
    engine = IFRS9Engine()

    # Defaulted loan -> Stage 3
    assert engine.assign_stage({"default_flag": 1, "delinq_2yrs": 0, "pd_score": 0.05}) == 3

    # DPD >= 90 -> Stage 3
    assert engine.assign_stage({"default_flag": 0, "delinq_2yrs": 90, "pd_score": 0.05}) == 3

    # DPD >= 30 -> Stage 2
    assert engine.assign_stage({"default_flag": 0, "delinq_2yrs": 30, "pd_score": 0.05}) == 2

    # SICR PD >= 0.25 -> Stage 2
    assert engine.assign_stage({"default_flag": 0, "delinq_2yrs": 0, "pd_score": 0.25}) == 2

    # Performing loan -> Stage 1
    assert engine.assign_stage({"default_flag": 0, "delinq_2yrs": 0, "pd_score": 0.10}) == 1


def test_calculate_lgd_capped():
    engine = IFRS9Engine()
    assert engine.calculate_lgd({"high_utilization_flag": 0, "high_dti_flag": 0}) == pytest.approx(0.45)
    assert engine.calculate_lgd({"high_utilization_flag": 1, "high_dti_flag": 0}) == pytest.approx(0.55)
    assert engine.calculate_lgd({"high_utilization_flag": 1, "high_dti_flag": 1}) == pytest.approx(0.60)


def test_ecl_engine_run_dataframe():
    engine = IFRS9Engine()
    df = pd.DataFrame([
        {
            "loan_amnt": 10000.0,
            "pd_score": 0.10,
            "default_flag": 0,
            "delinq_2yrs": 0,
            "high_utilization_flag": 0,
            "high_dti_flag": 0,
        },
        {
            "loan_amnt": 20000.0,
            "pd_score": 0.30,
            "default_flag": 0,
            "delinq_2yrs": 0,
            "high_utilization_flag": 1,
            "high_dti_flag": 1,
        },
    ])
    out = engine.run(df)
    assert list(out["stage"]) == [1, 2]
    assert (out["ecl"] > 0).all()
    assert out["ecl"].iloc[1] > out["ecl"].iloc[0]
