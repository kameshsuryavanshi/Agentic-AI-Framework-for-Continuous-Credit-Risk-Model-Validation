import ast
import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from graph.graph_queries import GraphQueries
from utils.logger import get_logger

logger = get_logger("dashboard_components")


class DashboardComponents:
    """Reusable Streamlit components backed by Neo4j with local CSV fallback."""

    def __init__(self):
        self.graph_queries = GraphQueries()

    def high_risk_table(self, fallback_df: pd.DataFrame | None = None):
        data = []
        if self.graph_queries.neo4j.is_available():
            try:
                data = self.graph_queries.get_high_risk_loans()
            except Exception as e:
                logger.warning(f"Neo4j high_risk_loans fallback: {e}")

        df = pd.DataFrame(data)
        if df.empty and fallback_df is not None and "pd_score" in fallback_df.columns:
            cols = [
                c for c in ["loan_amnt", "annual_inc", "dti", "int_rate", "pd_score", "stage", "ecl"]
                if c in fallback_df.columns
            ]
            df = (
                fallback_df[fallback_df["pd_score"] > 0.25][cols]
                .sort_values(by="pd_score", ascending=False)
                .head(100)
            )

        st.subheader("High Risk Loans (PD > 25%)")
        if df.empty:
            st.info("No High Risk Loans found.")
            return
        st.dataframe(df, use_container_width=True, hide_index=True)

    def stage_distribution(self, fallback_df: pd.DataFrame | None = None):
        data = []
        if self.graph_queries.neo4j.is_available():
            try:
                data = self.graph_queries.get_stage_distribution()
            except Exception as e:
                logger.warning(f"Neo4j stage_distribution fallback: {e}")

        df = pd.DataFrame(data)
        if (df.empty or "stage" not in df.columns or "total" not in df.columns) and fallback_df is not None and "stage" in fallback_df.columns:
            counts = fallback_df["stage"].value_counts().sort_index().reset_index()
            counts.columns = ["stage", "total"]
            counts["stage"] = counts["stage"].apply(lambda s: f"Stage {int(s)}")
            df = counts

        if df.empty or "stage" not in df.columns or "total" not in df.columns:
            st.info("Stage distribution data is not available.")
            return

        fig = px.pie(
            df,
            names="stage",
            values="total",
            title="IFRS 9 Portfolio Stage Distribution",
            color_discrete_sequence=["#003366", "#4682B4", "#708090"],
        )
        fig.update_layout(title_font_color="#003366")
        st.plotly_chart(fig, use_container_width=True)

    def drift_table(self):
        data = []
        if self.graph_queries.neo4j.is_available():
            try:
                data = self.graph_queries.get_drifted_features()
            except Exception as e:
                logger.warning(f"Neo4j drift_table fallback: {e}")

        df = pd.DataFrame(data)
        drift_csv = Path("outputs/reports/engine_drift_report.csv")
        if df.empty and drift_csv.exists():
            raw = pd.read_csv(drift_csv)
            rows = []
            for col in raw.columns:
                val = raw[col].iloc[0]
                if isinstance(val, str) and val.startswith("{"):
                    cleaned = re.sub(r"np\.(?:float|int)\d*\(([^)]+)\)", r"\1", val)
                    cleaned = cleaned.replace("np.True_", "True").replace("np.False_", "False")
                    parsed = ast.literal_eval(cleaned)
                    rows.append({
                        "Feature": col,
                        "PSI": float(parsed.get("psi", 0.0)),
                        "KS Stat": float(parsed.get("ks_stat", 0.0)),
                        "Drift Detected": bool(parsed.get("drift_detected", False)),
                    })
            if rows:
                df = pd.DataFrame(rows)

        if df.empty:
            st.info("No drift metrics found. Run `python app.py` to generate drift reports.")
            return

        st.dataframe(df, use_container_width=True, hide_index=True)
