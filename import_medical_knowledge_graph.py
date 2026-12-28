
import json
import math
import os
import re
from pathlib import Path

from neo4j import GraphDatabase


ROOT = Path(__file__).resolve().parent
GRAPH_FILE = ROOT / "medical_knowledge_graph.json"

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

BATCH_SIZE = 250


def load_graph():
    if not GRAPH_FILE.exists():
        raise FileNotFoundError(f"Graph file not found: {GRAPH_FILE}")

    with GRAPH_FILE.open("r", encoding="utf-8") as f:
        graph = json.load(f)

    nodes = graph.get("nodes", [])
    edges = graph.get("edges", [])

    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise ValueError("Nodes and edges must be JSON arrays.")

    node_ids = [node.get("id") for node in nodes]

    if any(not node_id for node_id in node_ids):
        raise ValueError("An ontology node is missing its ID.")

    if len(node_ids) != len(set(node_ids)):
        raise ValueError("Duplicate ontology node IDs found.")

    edge_ids = [edge.get("id") for edge in edges]

    if any(not edge_id for edge_id in edge_ids):
        raise ValueError("A semantic relationship is missing its ID.")

    if len(edge_ids) != len(set(edge_ids)):
        raise ValueError("Duplicate semantic relationship IDs found.")

    valid_ids = set(node_ids)

    for edge in edges:
        if edge.get("source") not in valid_ids:
            raise ValueError(
                f"Missing source ontology node: {edge.get('source')}"
            )

        if edge.get("target") not in valid_ids:
            raise ValueError(
                f"Missing target ontology node: {edge.get('target')}"
            )

        relation = edge.get("relation", "")

        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", relation):
            raise ValueError(f"Invalid relationship type: {relation}")

        confidence = edge.get("confidence")

        if confidence is not None:
            if (
                not isinstance(confidence, (int, float))
                or isinstance(confidence, bool)
                or not math.isfinite(confidence)
                or not 0 <= confidence <= 1
            ):
                raise ValueError(
                    f"Invalid confidence for edge {edge['id']}"
                )

        if not isinstance(edge.get("evidence", []), list):
            raise ValueError(
                f"Invalid evidence list for edge {edge['id']}"
            )

    return nodes, edges


def batches(items, size=BATCH_SIZE):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def import_nodes(tx, nodes):
    query = """
    UNWIND $rows AS row

    MERGE (n:OntologyConcept {id: row.id})

    SET n.cui = row.cui,
        n.name = row.name,
        n.canonical_name = row.canonical_name,
        n.ontology_class = row.ontology_class,
        n.semantic_types = row.semantic_types,
        n.best_score = row.best_score,
        n.mentions = row.mentions,
        n.chunk_ids = row.chunk_ids,
        n.node_origin = row.node_origin,
        n.requires_entity_validation =
            row.requires_entity_validation,
        n.raw_json = row.raw_json

    RETURN count(n) AS count
    """

    result = tx.run(query, rows=nodes)
    return result.single()["count"]


def import_edges(tx, edges):
    query = """
    UNWIND $rows AS row

    MATCH (source:OntologyConcept {id: row.source})
    MATCH (target:OntologyConcept {id: row.target})

    MERGE (source)-[r:SEMANTIC_RELATION {id: row.id}]->(target)

    SET r.relation_type = row.relation,
        r.confidence = row.confidence,
        r.validation_status = 'UNVALIDATED',
        r.evidence_count = row.evidence_count,
        r.evidence_json = row.evidence_json,
        r.raw_json = row.raw_json

    RETURN count(r) AS count
    """

    result = tx.run(query, rows=edges)
    return result.single()["count"]


def main():
    if not NEO4J_PASSWORD:
        raise RuntimeError(
            "NEO4J_PASSWORD is not configured in this PowerShell session."
        )

    nodes, edges = load_graph()

    # Convert JSON records into Neo4j-compatible properties.
    node_rows = []

    for node in nodes:
        node_rows.append({
            "id": node["id"],
            "cui": node.get("cui"),
            "name": node.get("name"),
            "canonical_name": node.get("canonical_name"),
            "ontology_class": node.get("ontology_class"),
            "semantic_types": node.get("semantic_types", []),
            "best_score": node.get("best_score"),
            "mentions": node.get("mentions", []),
            "chunk_ids": node.get("chunk_ids", []),
            "node_origin": node.get("node_origin"),
            "requires_entity_validation": bool(
                node.get("requires_entity_validation", False)
            ),
            "raw_json": json.dumps(
                node, ensure_ascii=False
            )
        })

    edge_rows = []

    for edge in edges:
        evidence = edge.get("evidence", [])

        edge_rows.append({
            "id": edge["id"],
            "source": edge["source"],
            "target": edge["target"],
            "relation": edge["relation"],
            "confidence": edge.get("confidence"),
            "evidence_count": len(evidence),
            "evidence_json": json.dumps(
                evidence, ensure_ascii=False
            ),
            "raw_json": json.dumps(
                edge, ensure_ascii=False
            )
        })

    print("\n========== MEDICAL KNOWLEDGE GRAPH ==========")
    print("File:", GRAPH_FILE.name)
    print("Ontology nodes:", len(node_rows))
    print("Semantic relationships:", len(edge_rows))
    print("Database:", NEO4J_URI)

    driver = GraphDatabase.driver(
        NEO4J_URI,
        auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
    )

    try:
        driver.verify_connectivity()

        with driver.session(database="neo4j") as session:

            # Separate label and unique ID constraint.
            session.run("""
                CREATE CONSTRAINT ontology_concept_id
                IF NOT EXISTS
                FOR (n:OntologyConcept)
                REQUIRE n.id IS UNIQUE
            """).consume()

            # Import ontology concepts.
            for batch in batches(node_rows):
                session.execute_write(import_nodes, batch)

            # Import evidence-backed semantic candidates.
            for batch in batches(edge_rows):
                session.execute_write(import_edges, batch)

            # Verify imported nodes.
            node_result = session.run("""
                MATCH (n:OntologyConcept)
                RETURN count(n) AS count
            """).single()

            # Verify imported semantic relationships.
            edge_result = session.run("""
                MATCH (:OntologyConcept)-[r:SEMANTIC_RELATION]->
                      (:OntologyConcept)
                RETURN count(r) AS count
            """).single()

            # Verify original graph remains present.
            original_result = session.run("""
                MATCH (n:MedicalGraphEntity)
                RETURN count(n) AS count
            """).single()

            mentions_result = session.run("""
                MATCH (:MedicalGraphEntity)-[r:MENTIONS]->
                      (:MedicalGraphEntity)
                RETURN count(r) AS count
            """).single()

            print("\n========== IMPORT RESULTS ==========")
            print(
                "OntologyConcept nodes:",
                node_result["count"]
            )
            print(
                "Semantic relationships:",
                edge_result["count"]
            )
            print(
                "Original MedicalGraphEntity nodes:",
                original_result["count"]
            )
            print(
                "Original MENTIONS relationships:",
                mentions_result["count"]
            )

            if node_result["count"] != len(nodes):
                raise RuntimeError("Ontology node count mismatch.")

            if edge_result["count"] != len(edges):
                raise RuntimeError("Semantic relationship count mismatch.")

            if original_result["count"] != 2565:
                raise RuntimeError("Original medical graph node check failed.")

            if mentions_result["count"] != 14623:
                raise RuntimeError(
                    "Original MENTIONS relationship check failed."
                )

            print("\nSUCCESS: Semantic graph imported and verified.")

    finally:
        driver.close()


if __name__ == "__main__":
    main()
