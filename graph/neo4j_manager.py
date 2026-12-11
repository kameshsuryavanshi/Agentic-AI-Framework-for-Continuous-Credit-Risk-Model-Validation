from neo4j import GraphDatabase

from config import settings
from utils.logger import get_logger

logger = get_logger("Neo4jManager")


class Neo4jManager:
    """Manages Neo4j driver lifecycle and Cypher query execution."""

    def __init__(self):
        self.driver = None
        try:
            self.driver = GraphDatabase.driver(
                settings.neo4j_uri,
                auth=(settings.neo4j_username, settings.neo4j_password),
                max_connection_lifetime=3600,
                max_connection_pool_size=50,
                connection_timeout=5,
            )
            logger.info(f"Neo4j driver initialized for {settings.neo4j_uri}")
        except Exception as e:
            logger.warning(f"Neo4j driver initialization failed: {e}")

    def is_available(self) -> bool:
        """Return True if Neo4j is reachable and responds to verify_connectivity."""
        if self.driver is None:
            return False
        try:
            self.driver.verify_connectivity()
            return True
        except Exception as e:
            logger.debug(f"Neo4j connectivity check failed: {e}")
            return False

    def execute_query(self, query, params=None):
        """Execute a Cypher query and return a list of record dicts."""
        if self.driver is None:
            raise ConnectionError("Neo4j driver is not initialized.")
        try:
            with self.driver.session(database=settings.neo4j_database) as session:
                result = session.run(query, params or {})
                return [r.data() for r in result]
        except Exception as e:
            logger.error(f"Query execution failed: {e}")
            raise

    def execute_batch_query(self, query, rows, batch_size=5000):
        """Execute a parameterized UNWIND batch query in chunks."""
        if self.driver is None:
            raise ConnectionError("Neo4j driver is not initialized.")
        total = len(rows)
        logger.info(f"Processing {total} rows in batches...")

        for i in range(0, total, batch_size):
            batch = rows[i:i + batch_size]
            try:
                with self.driver.session(database=settings.neo4j_database) as session:
                    session.run(query, {"rows": batch})
                logger.info(f"Inserted batch {i} -> {i + len(batch)}")
            except Exception as e:
                logger.error(f"Batch insert failed: {e}")
                raise

    def create_constraints(self):
        """Create uniqueness constraints for Borrower and Loan nodes."""
        logger.info("Creating database constraints...")
        queries = [
            """
            CREATE CONSTRAINT borrower_id IF NOT EXISTS
            FOR (b:Borrower)
            REQUIRE b.borrower_id IS UNIQUE
            """,
            """
            CREATE CONSTRAINT loan_id IF NOT EXISTS
            FOR (l:Loan)
            REQUIRE l.loan_id IS UNIQUE
            """,
        ]
        for q in queries:
            self.execute_query(q)

    def close(self):
        if self.driver is not None:
            self.driver.close()
