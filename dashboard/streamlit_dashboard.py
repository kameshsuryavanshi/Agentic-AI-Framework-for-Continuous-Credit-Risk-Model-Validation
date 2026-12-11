import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from agents.graph_agents import GraphRiskAgent
from agents.rag_pipeline import RegulatoryRAG
from dashboard.dashboard_components import DashboardComponents
from utils.logger import get_logger

logger = get_logger("dashboard")

st.set_page_config(
    page_title="Agentic AI Risk Intelligence Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
    <style>
        .reportview-container { background-color: #FAFAFA; }
        div[data-testid="stMetricContainer"] {
            background-color: #FFFFFF;
            border: 1px solid #E6E9EF;
            padding: 20px;
            border-radius: 6px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }
        h1, h2, h3 {
            color: #003366 !important;
            font-family: 'Segoe UI', Arial, sans-serif;
        }
    </style>
""", unsafe_allow_html=True)

COLOR_NAVY = "#003366"
COLOR_STEEL = "#4682B4"
COLOR_SLATE = "#708090"


@st.cache_data(show_spinner="Loading portfolio dataset...")
def load_portfolio_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource(show_spinner="Connecting to Graph Intelligence Mesh...")
def get_graph_agent() -> GraphRiskAgent:
    return GraphRiskAgent()


@st.cache_resource(show_spinner="Loading Regulatory Vector Store...")
def get_rag_components():
    rag = RegulatoryRAG()
    vs = rag.build_or_load_vectorstore()
    return rag, vs


dashboard = DashboardComponents()
graph_visualizer = get_graph_agent()

DATA_PATH = Path("data/processed/final_output.csv")
REPORT_PATH = Path("outputs/reports/final_validation_report.txt")
METRICS_PATH = Path("outputs/reports/model_performance_metrics.csv")

if not DATA_PATH.exists():
    st.error("Platform Fault: Target dataset 'data/processed/final_output.csv' cannot be located.")
    st.info("Run `python app.py` first to execute the quantitative pipeline and generate portfolio outputs.")
    st.stop()

df = load_portfolio_data(str(DATA_PATH))
df_chart_sample = df.sample(n=min(len(df), 50000), random_state=42)

# Sidebar Model Performance Card
st.sidebar.header("Model Validation Telemetry")
if METRICS_PATH.exists():
    m_df = pd.read_csv(METRICS_PATH)
    if not m_df.empty:
        row_m = m_df.iloc[0]
        st.sidebar.metric("ROC-AUC", f"{row_m.get('auc', 0):.4f}")
        st.sidebar.metric("Accuracy", f"{row_m.get('accuracy', 0):.4f}")
        st.sidebar.metric("Recall (Default)", f"{row_m.get('recall', 0):.4f}")
        st.sidebar.metric("F1 Score", f"{row_m.get('f1_score', 0):.4f}")
st.sidebar.markdown("---")
st.sidebar.caption(f"Dataset: `{DATA_PATH}` ({len(df):,} loans)")

# Executive Header
st.title("Agentic AI Risk Intelligence Platform")
st.markdown(
    "<p style='font-size: 1.15rem; color: #555555; margin-top: -15px;'>"
    "Multi-Agent Validation and Continuous Credit Risk Governance Architecture (IFRS 9 / Basel / EU AI Act)"
    "</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

# Primary KPI Monitoring Banner
total_loans = len(df)
default_rate = df["default_flag"].mean() if "default_flag" in df.columns else 0.0
avg_pd = df["pd_score"].mean() if "pd_score" in df.columns else 0.0
total_ecl = df["ecl"].sum() if "ecl" in df.columns else 0.0

kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
kpi_col1.metric("Monitored Operational Exposure", f"{total_loans:,}")
kpi_col2.metric("Observed Default Rate", f"{default_rate:.2%}")
kpi_col3.metric("Model Averaged PD", f"{avg_pd:.2%}")
kpi_col4.metric("Aggregate Provisioning Target (ECL)", f"${total_ecl:,.2f}")
st.markdown("<br>", unsafe_allow_html=True)

tab_analytics, tab_agentic, tab_governance = st.tabs([
    "Portfolio Quantitative Analytics",
    "Agentic Graph Verification",
    "Governance Reports & AI Assistant",
])

with tab_analytics:
    st.subheader("IFRS 9 Segment Allocations and Probability Distributions")
    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        dashboard.stage_distribution(fallback_df=df)

    with col_chart2:
        if "pd_score" in df_chart_sample.columns:
            fig_pd = px.histogram(
                df_chart_sample,
                x="pd_score",
                nbins=50,
                title="Probability of Default (PD) Distribution (50k Sample)",
                color_discrete_sequence=[COLOR_STEEL],
            )
            fig_pd.update_layout(
                title_font_color=COLOR_NAVY,
                xaxis_title="Predicted PD Score",
                yaxis_title="Loan Count",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_pd, use_container_width=True)

    st.markdown("---")
    col_chart3, col_chart4 = st.columns(2)

    with col_chart3:
        if "stage" in df.columns and "ecl" in df.columns:
            ecl_by_stage = df.groupby("stage")["ecl"].sum().reset_index()
            ecl_by_stage["stage"] = ecl_by_stage["stage"].apply(lambda s: f"Stage {int(s)}")
            fig_stage_ecl = px.bar(
                ecl_by_stage,
                x="stage",
                y="ecl",
                title="Total Expected Credit Loss (ECL) by IFRS 9 Stage",
                color_discrete_sequence=[COLOR_NAVY],
            )
            fig_stage_ecl.update_layout(plot_bgcolor="rgba(0,0,0,0)", title_font_color=COLOR_NAVY)
            st.plotly_chart(fig_stage_ecl, use_container_width=True)

    with col_chart4:
        if "ecl" in df_chart_sample.columns:
            fig_ecl = px.box(
                df_chart_sample,
                y="ecl",
                title="Expected Credit Loss (ECL) Dispersion (50k Sample)",
                color_discrete_sequence=[COLOR_SLATE],
            )
            fig_ecl.update_layout(plot_bgcolor="rgba(0,0,0,0)", title_font_color=COLOR_NAVY)
            st.plotly_chart(fig_ecl, use_container_width=True)

with tab_agentic:
    st.subheader("Autonomous Multi-Agent Governance Control Mesh")
    col_graph, col_drift = st.columns([3, 2])

    with col_graph:
        st.markdown("**Knowledge Graph Trace Visualization**")
        try:
            fig_graph = graph_visualizer.plot_graph()
            st.plotly_chart(fig_graph, use_container_width=True)
        except Exception as e:
            logger.warning(f"Graph plot fallback: {e}")
            st.info("Graph visualization unavailable.")

    with col_drift:
        st.markdown("**Algorithmic Real-Time Drift Audits (PSI / KS)**")
        dashboard.drift_table()

    st.markdown("---")
    dashboard.high_risk_table(fallback_df=df)

    st.markdown("---")
    st.subheader("Interactive Risk Topology Explorer")
    try:
        graph_path = graph_visualizer.save_interactive_graph()
        if graph_path and Path(graph_path).exists():
            with open(graph_path, "r", encoding="utf-8") as f:
                html_string = f.read()
            st.components.v1.html(html_string, height=600, scrolling=True)
        else:
            st.info("Interactive graph visualization will appear once portfolio data or Neo4j is populated.")
    except Exception as e:
        logger.warning(f"Interactive graph rendering skipped: {e}")
        st.info("Interactive graph visualization could not be loaded.")

with tab_governance:
    col_wf, col_assist = st.columns(2)

    with col_wf:
        st.subheader("Traceable Audit Reports & Pipeline Architecture")
        workflow_text = """
        [Step 1] Ingest loan records via Data Preprocessing Pipeline.
        [Step 2] Score default probabilities using XGBoost PD Model.
        [Step 3] Compute forward-looking provisions via IFRS 9 ECL Engine.
        [Step 4] Execute Drift Monitoring (PSI/KS) and Fairness/Bias Profiler.
        [Step 5] Ground observations via Regulatory RAG (FAISS + BGE) & GraphRAG.
        [Step 6] Compile audit-ready Governance Report via LangGraph Agents.
        """
        st.code(workflow_text, language="text")

        st.markdown("**Automated Agentic Validation Review Output**")
        if REPORT_PATH.exists():
            with open(REPORT_PATH, "r", encoding="utf-8") as f:
                report_content = f.read()
            st.text_area("Final Trace Report Workspace", report_content, height=350)
        else:
            st.info("Run `python app.py` to generate the full LangGraph validation report.")

    with col_assist:
        st.subheader("Regulatory RAG & GraphRAG AI Assistant")
        st.markdown("Query the IFRS 9, Basel, RBI, and EU AI Act regulatory vector store:")
        user_query = st.text_input(
            label="Regulatory / Governance Query",
            placeholder="e.g., What are the IFRS 9 Stage 2 SICR requirements?",
        )
        if user_query:
            try:
                rag, vs = get_rag_components()
                context = rag.retrieve_context(vs, user_query, k=3)
                st.markdown("**Retrieved Regulatory Context (FAISS + BGE-Small):**")
                st.info(context)
            except Exception as e:
                st.warning(f"RAG retrieval unavailable: {e}")

        st.markdown("---")
        graph_query = st.text_input("Ask GraphRAG (Neo4j Cypher QA)", placeholder="e.g., Show top 10 high-risk borrowers")
        if graph_query:
            response = graph_visualizer.graph_reasoning(graph_query)
            st.json(response)
