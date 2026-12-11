from contextlib import asynccontextmanager
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from config import PD_MODEL_FILE, REPORT_DIR
from models.ecl_engine import IFRS9Engine
from models.risk_model import CreditRiskModel
from utils.logger import get_logger

logger = get_logger("fastapi")

risk_model = CreditRiskModel()
ecl_engine = IFRS9Engine()
_model_loaded = False


def ensure_model_loaded() -> bool:
    """Load the persisted PD model if it exists on disk."""
    global _model_loaded
    if _model_loaded:
        return True
    if PD_MODEL_FILE.exists():
        risk_model.load_model()
        _model_loaded = True
        return True
    logger.warning(f"PD model artifact not found at {PD_MODEL_FILE}")
    return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_model_loaded()
    yield


app = FastAPI(
    title="Agentic AI Credit Risk API",
    description=(
        "Production inference and IFRS 9 Expected Credit Loss (ECL) "
        "scoring gateway for continuous credit risk model validation."
    ),
    version="1.1.0",
    lifespan=lifespan,
)


class LoanRequest(BaseModel):
    loan_amnt: float = Field(..., gt=0, description="Requested loan amount ($)")
    annual_inc: float = Field(..., ge=0, description="Borrower annual income ($)")
    dti: float = Field(..., ge=0, description="Debt-to-income ratio (%)")
    revol_util: float = Field(..., ge=0, description="Revolving line utilization (%)")
    installment: float = Field(..., gt=0, description="Monthly installment ($)")
    fico_range_low: int = Field(..., ge=300, le=850)
    fico_range_high: int = Field(..., ge=300, le=850)
    open_acc: int = Field(..., ge=0, description="Number of open credit lines")
    revol_bal: float = Field(..., ge=0, description="Total credit revolving balance ($)")
    term: int = Field(default=36, description="Loan term in months (36 or 60)")
    int_rate: float = Field(default=12.5, ge=0, description="Interest rate (%)")
    pub_rec: float = Field(default=0.0, ge=0)
    mort_acc: float = Field(default=1.0, ge=0)
    pub_rec_bankruptcies: float = Field(default=0.0, ge=0)
    total_acc: Optional[int] = Field(default=None, ge=0)


@app.get("/")
def home():
    return {
        "service": "Agentic AI Credit Risk API",
        "version": "1.1.0",
        "model_loaded": ensure_model_loaded(),
    }


@app.get("/health")
def health():
    loaded = ensure_model_loaded()
    return {
        "status": "healthy" if loaded else "degraded",
        "model_loaded": loaded,
        "model_path": str(PD_MODEL_FILE),
    }


@app.get("/validation/summary")
def validation_summary():
    metrics_path = REPORT_DIR / "model_performance_metrics.csv"
    if not metrics_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Model performance metrics not found. Run the training pipeline first.",
        )
    df_metrics = pd.read_csv(metrics_path)
    return {"model_metrics": df_metrics.to_dict(orient="records")[0]}


@app.post("/predict")
def predict(request: LoanRequest):
    if not ensure_model_loaded():
        raise HTTPException(
            status_code=503,
            detail="PD model artifact is not loaded. Run `python app.py` to train and persist the model.",
        )

    logger.info("Received prediction request")

    total_acc = request.total_acc if request.total_acc is not None else max(request.open_acc, 1)
    data = pd.DataFrame([{
        "loan_amnt": request.loan_amnt,
        "term": request.term,
        "int_rate": request.int_rate,
        "installment": request.installment,
        "annual_inc": request.annual_inc,
        "dti": request.dti,
        "fico_range_low": request.fico_range_low,
        "fico_range_high": request.fico_range_high,
        "open_acc": request.open_acc,
        "pub_rec": request.pub_rec,
        "revol_bal": request.revol_bal,
        "revol_util": request.revol_util,
        "mort_acc": request.mort_acc,
        "pub_rec_bankruptcies": request.pub_rec_bankruptcies,
        "loan_income_ratio": request.loan_amnt / (request.annual_inc + 1.0),
        "installment_income_ratio": request.installment / ((request.annual_inc / 12.0) + 1.0),
        "revol_balance_ratio": request.revol_bal / (request.annual_inc + 1.0),
        "credit_line_ratio": request.open_acc / (total_acc + 1.0),
        "high_utilization_flag": int(request.revol_util > 80),
        "high_dti_flag": int(request.dti > 35),
    }])

    pd_score = float(risk_model.predict_probability(data)[0])
    data["pd_score"] = pd_score
    data["default_flag"] = 0
    data["stage"] = data.apply(ecl_engine.assign_stage, axis=1)
    data["lgd"] = data.apply(ecl_engine.calculate_lgd, axis=1)
    data["ead"] = data.apply(ecl_engine.calculate_ead, axis=1)
    data["ecl"] = data.apply(ecl_engine.calculate_ecl, axis=1)

    return {
        "pd_score": round(pd_score, 4),
        "stage": int(data["stage"].iloc[0]),
        "lgd": round(float(data["lgd"].iloc[0]), 4),
        "ead": round(float(data["ead"].iloc[0]), 2),
        "ecl": round(float(data["ecl"].iloc[0]), 2),
    }
