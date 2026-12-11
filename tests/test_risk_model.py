import numpy as np
import pandas as pd

from models.risk_model import CreditRiskModel


def test_credit_risk_model_train_predict_and_align():
    rng = np.random.default_rng(123)
    n = 300
    df = pd.DataFrame({
        "loan_amnt": rng.uniform(5000, 30000, n),
        "annual_inc": rng.uniform(30000, 120000, n),
        "dti": rng.uniform(5, 40, n),
        "default_flag": rng.integers(0, 2, n),
    })

    model = CreditRiskModel()
    X_train, X_test, y_train, y_test = model.prepare_data(df)
    model.train(X_train, y_train)
    metrics = model.evaluate(X_test, y_test)

    assert "auc" in metrics
    assert 0.0 <= metrics["auc"] <= 1.0

    # Verify feature alignment handles missing/reordered columns gracefully
    partial_input = pd.DataFrame([{"dti": 20.0, "loan_amnt": 15000.0}])
    probs = model.predict_probability(partial_input)
    assert len(probs) == 1
    assert 0.0 <= float(probs[0]) <= 1.0
