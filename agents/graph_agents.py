from pathlib import Path

import networkx as nx
import plotly.graph_objects as go
from langchain_google_genai import ChatGoogleGenerativeAI
from pyvis.network import Network

from graph.graph_queries import GraphQueries
from graph.graph_rag_pipeline import GraphRAGPipeline
from config import settings
from utils.helpers import extract_llm_text
from utils.logger import get_logger


logger = get_logger("graph_agents")


class GraphRiskAgent:

    def __init__(self):

        self.graph_queries = GraphQueries()

        self.graph_rag = GraphRAGPipeline()

        self.llm = None
        if settings.google_api_key:
            self.llm = ChatGoogleGenerativeAI(
                model=settings.gemini_model,
                google_api_key=settings.google_api_key,
                temperature=0.2,
            )

    # =====================================================
    # HIGH RISK ANALYSIS
    # =====================================================

    def analyze_high_risk_loans(self):

        results = (
            self.graph_queries
            .get_high_risk_loans()
        )

        prompt = f"""

        Analyze these high-risk loans.

        Data:
        {results}

        Generate:
        - portfolio risks
        - concentration analysis
        - recommendations
        - executive summary

        """

        response = self.llm.invoke(prompt)

        return extract_llm_text(response.content)

    # =====================================================
    # STAGE 3 ANALYSIS
    # =====================================================

    def analyze_stage3_loans(self):

        results = (
            self.graph_queries
            .get_stage_3_loans()
        )

        prompt = f"""

        Analyze Stage 3 loans.

        Data:
        {results}

        Generate:
        - impairment analysis
        - default behavior
        - risk summary

        """

        response = self.llm.invoke(prompt)

        return extract_llm_text(response.content)

    # =====================================================
    # GRAPH RAG QUERY
    # =====================================================

    def graph_reasoning(
        self,
        question
    ):

        result = self.graph_rag.ask_graph(
            question
        )

        return result

    def build_graph(self):

        G = nx.Graph()

        try:
            if self.graph_queries.neo4j.is_available():
                records = self.graph_queries.neo4j.execute_query("""
                MATCH (b:Borrower)-[:HAS_LOAN]->(l:Loan)
                RETURN b.borrower_id AS borrower,
                    l.loan_id AS loan
                LIMIT 1000
                """)

                for row in records:
                    borrower = str(row["borrower"])
                    loan = str(row["loan"])
                    G.add_node(borrower, type="Borrower")
                    G.add_node(loan, type="Loan")
                    G.add_edge(borrower, loan)
        except Exception as e:
            logger.warning(f"Neo4j graph build unavailable, using local fallback: {e}")

        if G.number_of_nodes() == 0:
            G = self._build_local_fallback_graph()

        return G

    def _build_local_fallback_graph(self, max_loans: int = 35):
        """Build a local NetworkX risk-topology graph from processed portfolio output."""
        import pandas as pd

        G = nx.Graph()
        output_path = Path("data/processed/final_output.csv")
        if not output_path.exists():
            return G

        try:
            cols = [c for c in ["loan_amnt", "pd_score", "stage", "high_dti_flag", "high_utilization_flag"]
                    if c in pd.read_csv(output_path, nrows=1).columns]
            df_sample = pd.read_csv(output_path, usecols=cols, nrows=5000)
            if "pd_score" in df_sample.columns:
                df_sample = df_sample.sort_values("pd_score", ascending=False).head(max_loans)
            else:
                df_sample = df_sample.head(max_loans)

            for idx, row in df_sample.iterrows():
                loan_node = f"Loan_{idx}"
                stage_val = int(row.get("stage", 1))
                stage_node = f"IFRS9_Stage_{stage_val}"

                G.add_node(loan_node, type="Loan")
                G.add_node(stage_node, type="Borrower")
                G.add_edge(stage_node, loan_node)

                if row.get("high_dti_flag", 0) == 1:
                    G.add_node("Driver_High_DTI", type="Borrower")
                    G.add_edge("Driver_High_DTI", loan_node)
                if row.get("high_utilization_flag", 0) == 1:
                    G.add_node("Driver_High_Util", type="Borrower")
                    G.add_edge("Driver_High_Util", loan_node)
        except Exception as e:
            logger.warning(f"Local fallback graph build failed: {e}")

        return G

    def plot_graph(self):

        G = self.build_graph()

        if G.number_of_nodes() == 0:
            fig = go.Figure()
            fig.update_layout(
                title="No graph data available",
                showlegend=False
            )
            return fig

        pos = nx.spring_layout(G, seed=42)

        edge_x, edge_y = [], []
        for source, target in G.edges():
            x0, y0 = pos[source]
            x1, y1 = pos[target]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

        edge_trace = go.Scatter(
            x=edge_x,
            y=edge_y,
            line=dict(width=0.5, color="#888888"),
            hoverinfo="none",
            mode="lines"
        )

        node_x = [pos[node][0] for node in G.nodes()]
        node_y = [pos[node][1] for node in G.nodes()]
        node_text = [str(node) for node in G.nodes()]
        node_colors = [
            "#003366" if G.nodes[node].get("type") == "Borrower" else "#4682B4"
            for node in G.nodes()
        ]

        node_trace = go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_text,
            textposition="top center",
            hoverinfo="text",
            marker=dict(size=12, color=node_colors)
        )

        fig = go.Figure(data=[edge_trace, node_trace])
        fig.update_layout(
            title="Knowledge Graph Trace",
            showlegend=False,
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
        )

        return fig

    def save_interactive_graph(self):

        G = self.build_graph()

        if G.number_of_nodes() == 0:
            logger.warning("No nodes found in graph to visualize.")
            return None

        net = Network(
            height="750px",
            width="100%",
            bgcolor="#111111",
            font_color="white",
            notebook=False
        )

        for node in G.nodes():
            net.add_node(
                str(node),
                label=str(node),
                color="#003366" if G.nodes[node].get("type") == "Borrower" else "#4682B4"
            )

        for source, target in G.edges():
            net.add_edge(str(source), str(target))

        output_dir = Path("outputs/graphs")
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = output_dir / "knowledge_graph.html"
        net.save_graph(str(output_path))

        return str(output_path)
