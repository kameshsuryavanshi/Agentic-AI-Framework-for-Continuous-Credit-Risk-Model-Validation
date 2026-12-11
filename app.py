import argparse
from pathlib import Path

import pandas as pd

from agents.ai_agents import AgentFactory
from agents.graph_agents import GraphRiskAgent
from agents.rag_pipeline import RegulatoryRAG
from agents.workflow import ValidationWorkflow
from config import PROCESSED_DATA_DIR, RAW_DATA_DIR, REPORT_DIR, settings
from graph.graph_builder import CreditRiskGraphBuilder
from graph.neo4j_manager import Neo4jManager
from models.ecl_engine import IFRS9Engine
from models.preprocessing import LendingClubPreprocessor
from models.risk_model import CreditRiskModel
from models.validation import ValidationEngine
from utils.helpers import extract_llm_text
from utils.logger import get_logger

logger = get_logger("main")


def run_pipeline(
    sample_size: int | None = None,
    skip_agents: bool = False,
    skip_graph: bool = False,
) -> dict:
    """Execute the end-to-end credit risk modeling, IFRS 9 ECL, validation, and governance pipeline."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load or preprocess dataset
    dataset_path = RAW_DATA_DIR / "lending_club" / "accepted_2007_to_2018Q4.csv"
    processed_parquet_path = PROCESSED_DATA_DIR / "final_dataset.parquet"
    processed_csv_path = PROCESSED_DATA_DIR / "processed_features.csv"

    if processed_parquet_path.exists():
        logger.info("Loading processed dataset from cache...")
        df = pd.read_parquet(processed_parquet_path)
    else:
        logger.info("Running preprocessing pipeline...")
        preprocessor = LendingClubPreprocessor()
        df = preprocessor.run_pipeline(dataset_path)
        df.to_parquet(processed_parquet_path, index=False)
        df.head(1000).to_csv(processed_csv_path, index=False)
        logger.info(f"Dataset cached to {processed_parquet_path}")

    if sample_size and len(df) > sample_size:
        logger.info(f"Sampling {sample_size:,} stratified rows for pipeline run...")
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)

    # 2. Train PD Model & Save Artifacts
    logger.info("Training PD model...")
    risk_model = CreditRiskModel()
    X_train, X_test, y_train, y_test = risk_model.prepare_data(df)
    risk_model.train(X_train, y_train)
    metrics = risk_model.evaluate(X_test, y_test)
    risk_model.save_model()
    logger.info(f"Model Metrics: {metrics}")

    pd.DataFrame([metrics]).to_csv(REPORT_DIR / "model_performance_metrics.csv", index=False)
    df["pd_score"] = risk_model.predict_probability(df.drop(columns=["default_flag"]))

    # 3. IFRS 9 ECL Engine
    logger.info("Running IFRS 9 ECL engine...")
    ecl_engine = IFRS9Engine()
    df = ecl_engine.run(df)
    if df is None or len(df) == 0:
        raise ValueError("ECL engine returned empty dataframe")

    final_output_path = PROCESSED_DATA_DIR / "final_output.csv"
    df.to_csv(final_output_path, index=False)
    logger.info(f"Saved portfolio ECL output ({len(df):,} rows) to {final_output_path}")

    # 4. Statistical Validation (Drift, Bias, Risk Distribution)
    logger.info("Running validation engine...")
    validator = ValidationEngine()
    validation_results = validator.run_validation(df)

    for key in ["summary", "drift", "bias", "risk_distribution"]:
        if key in validation_results and isinstance(validation_results[key], dict):
            pd.DataFrame([validation_results[key]]).to_csv(
                REPORT_DIR / f"engine_{key}_report.csv", index=False
            )

    # 5. Optional Knowledge Graph & GraphRAG
    graph_risk_summary = {
        "high_risk_borrowers": [],
        "risk_clusters": [],
        "macro_drift_links": [],
    }
    if not skip_graph and Neo4jManager().is_available():
        logger.info("Building Neo4j Knowledge Graph...")
        graph_builder = CreditRiskGraphBuilder()
        drift_data = validation_results.get("drift_analysis", validation_results.get("drift", {}))
        graph_builder.build_graph(df=df, drift_results=drift_data)

        if settings.google_api_key:
            graph_agent = GraphRiskAgent()
            graph_analysis = graph_agent.analyze_high_risk_loans()
            if isinstance(graph_analysis, dict):
                graph_risk_summary.update(graph_analysis)
            else:
                graph_risk_summary["raw_text_insights"] = str(graph_analysis)
    else:
        logger.info("Skipping Neo4j graph build (disabled or Neo4j unavailable).")

    # 6. Multi-Agent LangGraph Governance Workflow
    final_report_text = ""
    if not skip_agents and settings.google_api_key:
        logger.info("Initializing Regulatory RAG & LangGraph agents...")
        rag = RegulatoryRAG()
        vector_store = rag.build_or_load_vectorstore()
        agents = AgentFactory(vector_store).build_agents()
        workflow = ValidationWorkflow(agents)

        workflow_state = {
            "portfolio_summary": validation_results.get("summary", {}),
            "model_metrics": metrics,
            "drift_metrics": validation_results.get("drift", {}),
            "bias_metrics": validation_results.get("bias", {}),
            "risk_distribution": validation_results.get("risk_distribution", {}),
            "graph_insights": graph_risk_summary,
        }
        final_report = workflow.run(workflow_state)
        final_report_text = extract_llm_text(final_report["final_report"])

        report_path = REPORT_DIR / "final_validation_report.txt"
        report_path.write_text(final_report_text, encoding="utf-8")
        logger.info(f"Final validation report saved to {report_path}")
    else:
        logger.info("Skipping LLM multi-agent workflow (disabled or GOOGLE_API_KEY not set).")

    return {
        "metrics": metrics,
        "validation_results": validation_results,
        "final_report": final_report_text,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Agentic AI Framework for Continuous Credit Risk Model Validation"
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Optional row sample size for faster local runs (default: full dataset).",
    )
    parser.add_argument(
        "--skip-agents",
        action="store_true",
        help="Skip LLM LangGraph multi-agent workflow execution.",
    )
    parser.add_argument(
        "--skip-graph",
        action="store_true",
        help="Skip Neo4j knowledge graph ingestion.",
    )
    args = parser.parse_args()
    run_pipeline(
        sample_size=args.sample,
        skip_agents=args.skip_agents,
        skip_graph=args.skip_graph,
    )


if __name__ == "__main__":
    main()
