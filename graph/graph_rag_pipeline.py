from langchain_neo4j import Neo4jGraph
from langchain_google_genai import ChatGoogleGenerativeAI

from config import settings
from utils.helpers import extract_llm_text
from utils.logger import get_logger

logger = get_logger("graph_rag")


class GraphRAGPipeline:
    """Natural-language-to-Cypher GraphRAG pipeline with graceful offline fallback."""

    def __init__(self):
        logger.info("Initializing GraphRAG pipeline")
        self.graph = None
        self.llm = None

        try:
            self.graph = Neo4jGraph(
                url=settings.neo4j_uri,
                username=settings.neo4j_username,
                password=settings.neo4j_password,
                database=settings.neo4j_database,
            )
        except Exception as e:
            logger.warning(f"Neo4jGraph unavailable (running in offline fallback mode): {e}")

        if settings.google_api_key:
            try:
                self.llm = ChatGoogleGenerativeAI(
                    model=settings.gemini_model,
                    google_api_key=settings.google_api_key,
                    temperature=0,
                )
            except Exception as e:
                logger.warning(f"Gemini LLM unavailable for GraphRAG: {e}")

    def query(self, cypher_query: str):
        if self.graph is None:
            return {
                "success": False,
                "error": "Neo4j graph connection is unavailable.",
            }
        try:
            logger.info("Executing graph query")
            result = self.graph.query(cypher_query)
            return {"success": True, "data": result}
        except Exception as e:
            logger.error(f"Graph query failed: {e}")
            return {"success": False, "error": str(e)}

    def ask_graph(self, question: str):
        """Convert a natural language question into a Neo4j Cypher query and execute it."""
        if self.graph is None:
            return {
                "success": False,
                "error": (
                    "Neo4j is not connected. Start Neo4j on "
                    f"{settings.neo4j_uri} to enable live Cypher GraphRAG queries."
                ),
            }
        if self.llm is None:
            return {
                "success": False,
                "error": "GOOGLE_API_KEY is not configured for Cypher generation.",
            }

        try:
            logger.info(f"Graph question: {question}")
            prompt = f"""
            You are a Credit Risk Graph AI assistant.
            Convert the following question into a Neo4j Cypher query.

            Question:
            {question}

            Return ONLY the Cypher query string. Do not include markdown formatting, explanations, or surrounding text.
            """
            response = self.llm.invoke(prompt)
            if hasattr(response, "content"):
                cypher_query = extract_llm_text(response.content).strip()
            elif hasattr(response, "text"):
                cypher_query = response.text.strip()
            else:
                cypher_query = str(response).strip()

            logger.info(f"Generated Cypher: {cypher_query}")
            graph_result = self.graph.query(cypher_query)
            return {
                "success": True,
                "query": cypher_query,
                "result": graph_result,
            }
        except Exception as e:
            logger.error(f"Graph QA failed: {e}")
            return {"success": False, "error": str(e)}

    def ask(self, question: str):
        """Backward-compatible alias for ask_graph."""
        return self.ask_graph(question)
