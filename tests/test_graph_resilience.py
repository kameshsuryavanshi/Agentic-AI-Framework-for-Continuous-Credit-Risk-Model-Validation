from agents.graph_agents import GraphRiskAgent
from graph.graph_rag_pipeline import GraphRAGPipeline


def test_graph_rag_graceful_when_neo4j_offline():
    pipeline = GraphRAGPipeline()
    # Even if Neo4j is offline in CI/sandbox, ask_graph and ask should return a structured dict
    res = pipeline.ask_graph("Show top 5 high risk loans")
    assert isinstance(res, dict)
    assert "success" in res

    res_alias = pipeline.ask("Show top 5 high risk loans")
    assert isinstance(res_alias, dict)


def test_graph_agent_fallback_plot():
    agent = GraphRiskAgent()
    fig = agent.plot_graph()
    assert fig is not None
    assert hasattr(fig, "data")
