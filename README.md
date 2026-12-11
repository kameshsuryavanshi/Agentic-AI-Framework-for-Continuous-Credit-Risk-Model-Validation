# Agentic AI Framework for Continuous Credit Risk Model Validation

**An end-to-end, production-oriented Model Risk Management (MRM) and IFRS 9 Expected Credit Loss (ECL) platform combining calibrated XGBoost risk modeling, statistical drift/bias monitoring, LangGraph multi-agent orchestration, Regulatory RAG (FAISS + BGE), and Neo4j GraphRAG.**

---

## Executive Summary

In regulated financial institutions, credit risk models (Probability of Default, Loss Given Default, Exposure at Default) require continuous validation under **IFRS 9**, **Basel III/IV**, **ECB SSM**, **RBI Digital Lending**, and **EU AI Act (Annex III)** mandates. Traditional validation is manual, periodic, and siloed across data science, risk, and compliance teams.

This project implements an **automated, continuous credit risk validation system** trained on **2,260,701 LendingClub loan records** that:
1. **Predicts calibrated Probability of Default (PD)** using XGBoost across 20 engineered credit features (`ROC-AUC: 0.7202`, `Accuracy: 86.98%`).
2. **Computes forward-looking IFRS 9 Expected Credit Loss (ECL)** with automated Stage 1 / Stage 2 (SICR) / Stage 3 classification and multi-scenario macroeconomic weighting (`60% Base / 30% Adverse / 10% Severe`).
3. **Monitors model health continuously** using Population Stability Index (PSI) and Kolmogorov-Smirnov (KS) drift tests plus segment-level disparity/bias checks.
4. **Orchestrates specialized AI validation agents (LangGraph + Gemini)** grounded in a **FAISS Regulatory Vector Store** (`BAAI/bge-small-en-v1.5`) built from real regulatory PDFs (IFRS 9, EU AI Act Annex III, ECB SSM Priorities, RBI Digital Lending Directions).
5. **Models borrower-loan-risk relationships in Neo4j GraphRAG** (with automatic NetworkX local fallback when Neo4j is offline) and serves real-time scoring and governance via **FastAPI** and **Streamlit**.

---

## System Architecture

```mermaid
flowchart LR
    A["LendingClub Raw Data (2.26M Loans)"] --> B["Preprocessing & Feature Engineering (20 Features)"]
    B --> C["XGBoost PD Model"]
    C --> D["IFRS 9 ECL Engine (Stage 1/2/3, LGD, EAD, ECL)"]
    D --> E["Validation Engine (PSI, KS Drift, Bias)"]
    D --> F["Neo4j Knowledge Graph / NetworkX Fallback"]
    G["Regulatory PDFs (IFRS 9, EU AI Act, ECB, RBI)"] --> H["FAISS Vector Store (BGE-Small)"]
    E --> I["LangGraph Multi-Agent Workflow (Risk, Drift, Bias, Governance)"]
    H --> I
    F --> I
    I --> J["Audit-Ready Validation Report"]
    C --> K["FastAPI Inference Gateway (/predict, /health)"]
    D --> L["Streamlit Risk Intelligence Dashboard"]
```

---

## Key Capabilities & Engineering Highlights

| Layer | Implementation | Purpose |
| :--- | :--- | :--- |
| **Quantitative Modeling** | `models/risk_model.py`, `models/ecl_engine.py` | Calibrated XGBoost PD scoring, schema-aligned inference, IFRS 9 staging & scenario-weighted ECL |
| **Statistical Validation** | `models/validation.py` | Automated PSI (`> 0.2` threshold), KS two-sample drift detection, and portfolio fairness/bias profiling |
| **Multi-Agent Orchestration** | `agents/workflow.py`, `agents/ai_agents.py` | Stateful LangGraph DAG coordinating Risk Review, Drift, Bias, and Regulatory Governance agents |
| **Regulatory RAG** | `agents/rag_pipeline.py` | Local `BAAI/bge-small-en-v1.5` embeddings + FAISS index over 4 regulatory PDFs in `docs/regulatory_docs/` |
| **GraphRAG & Resilience** | `graph/graph_rag_pipeline.py`, `agents/graph_agents.py` | Natural-language-to-Cypher GraphRAG with graceful NetworkX fallback when Neo4j is offline |
| **Serving & UI** | `api/fastapi_server.py`, `dashboard/streamlit_dashboard.py` | FastAPI REST scoring endpoint (`/predict`) and multi-tab Streamlit governance dashboard |
| **Automated Testing** | `tests/` (`pytest`) | Unit and integration tests covering ECL rules, PSI/KS drift, model alignment, FastAPI, and GraphRAG fallback |

---

## Verified Benchmark Results (2.26M Loan Dataset)

- **Dataset Scale:** `2,260,701` loans (`20` engineered features + `default_flag`)
- **PD Model (XGBoost):** `ROC-AUC = 0.7202` | `Accuracy = 86.98%`
- **Drift Audit (Stage 1 vs. Stage 2/3):**
  - `annual_inc`: `PSI = 0.0866` (`KS = 0.1208`) — Stable
  - `loan_amnt`: `PSI = 0.1007` (`KS = 0.1519`) — Stable
  - `dti`: `PSI = 0.1320` (`KS = 0.1599`) — Stable
  - `revol_util`: `PSI = 0.0696` (`KS = 0.1118`) — Stable
  - `pd_score`: `PSI = 0.7912` (`KS = 0.5276`) — Drift Detected (expected across IFRS 9 stage separation)

---

## Quickstart

### 1. Environment Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file (optional for offline ML/API/Dashboard; required for live Gemini LLM agents & Neo4j):
```env
GOOGLE_API_KEY=your_gemini_api_key
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password
```

### 2. Run the End-to-End Validation Pipeline
```bash
# Full pipeline (ML + IFRS 9 ECL + Validation + GraphRAG + LangGraph Agents)
python app.py

# Fast local run without LLM/Neo4j calls
python app.py --sample 50000 --skip-agents --skip-graph
```

### 3. Start the FastAPI Scoring Service
```bash
uvicorn api.fastapi_server:app --host 0.0.0.0 --port 8000 --reload
```
- Interactive Swagger docs: `http://localhost:8000/docs`
- Health check: `GET /health`
- Real-time PD + IFRS 9 ECL scoring: `POST /predict`

### 4. Launch the Streamlit Risk Intelligence Dashboard
```bash
streamlit run dashboard/streamlit_dashboard.py
```

### 5. Run the Test Suite
```bash
pytest -v
```

---

## Project Structure

```text
├── agents/                  # LangGraph workflow, Regulatory RAG, and GraphRiskAgent
├── api/                     # FastAPI inference & validation gateway
├── dashboard/               # Streamlit executive dashboard & Plotly/PyVis components
├── docs/regulatory_docs/    # Source regulatory PDFs (IFRS 9, EU AI Act, ECB SSM, RBI)
├── graph/                   # Neo4j manager, graph builder, Cypher templates, GraphRAG
├── models/                  # Preprocessing, XGBoost PD model, IFRS 9 ECL engine, PSI/KS validation
├── tests/                   # Pytest unit & integration test suite
├── utils/                   # Centralized logging & helper utilities
├── app.py                   # CLI pipeline orchestrator
├── config.py                # Pydantic settings & directory configuration
└── pyproject.toml           # Pytest configuration
```
