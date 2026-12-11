from anyio import Path
from langchain_google_genai import ChatGoogleGenerativeAI

from graph.graph_queries import GraphQueries

from graph.graph_rag_pipeline import GraphRAGPipeline

from config import settings

from utils.logger import get_logger

from pyvis.network import Network

logger = get_logger("graph_agents")


class GraphRiskAgent:

    def __init__(self):

        self.graph_queries = GraphQueries()

        self.graph_rag = GraphRAGPipeline()

        self.llm = ChatGoogleGenerativeAI(

            model="gemini-2.5-flash",

            google_api_key=settings.google_api_key,

            temperature=0.2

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

        return response.content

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

        return response.content

    # =====================================================
    # GRAPH RAG QUERY
    # =====================================================

    def graph_reasoning(
        self,
        question
    ):

        return self.graph_rag.ask_graph(
            question
        )

    # =====================================================
    # SAVE HTML GRAPH
    # =====================================================

    def save_interactive_graph(self):
        """
        Builds the graph, visualizes it, saves it to HTML, and returns the file path string.
        Fixes Issue 4: Ensures a string path is returned, not a tuple from save_graph.
        """
        # Ensure the graph is built
        G = self.build_graph()

        if G.number_of_nodes() == 0:
            logger.warning("No nodes found in graph to visualize.")
            return None

        # Initialize the network visualization
        net = Network(
            height="750px",
            width="100%",
            bgcolor="#111111",
            font_color="white",
            notebook=False  # Explicitly set to avoid notebook-specific issues
        )

        # Add nodes
        for node in G.nodes():
            net.add_node(
                str(node),
                label=str(node)
            )

        # Add edges
        for edge in G.edges():
            net.add_edge(
                str(edge),
                str(edge)
            )

        # Ensure output directory exists
        Path("outputs/graphs").mkdir(parents=True, exist_ok=True)

        output_path = "outputs/graphs/knowledge_graph.html"

        # Save the graph
        # save_graph returns a tuple (success, path) in some versions,
        # but we strictly need the path string for Streamlit.
        net.save_graph(output_path)

        # FIX: Explicitly return the string path, ignoring the return value of save_graph
        return output_path
