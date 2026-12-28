import os
from neo4j import GraphDatabase

URI = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687")
USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
PASSWORD = os.getenv("NEO4J_PASSWORD")

if not PASSWORD:
    raise RuntimeError("NEO4J_PASSWORD is not configured.")

driver = GraphDatabase.driver(
    URI,
    auth=(USERNAME, PASSWORD)
)

try:
    driver.verify_connectivity()

    with driver.session(database="neo4j") as session:
        result = session.run("RETURN 1 AS test")
        print("Database test:", result.single()["test"])

    print("Connected successfully to Neo4j!")

finally:
    driver.close()