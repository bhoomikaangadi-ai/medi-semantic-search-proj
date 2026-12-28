
# ============================================================
# NEO4J MEDICAL GRAPH RETRIEVER
# Dynamic, evidence-driven graph retrieval
# ============================================================

import os
from neo4j import GraphDatabase


# ============================================================
# NEO4J CONFIGURATION
# ============================================================

NEO4J_URI = os.getenv(
    "NEO4J_URI",
    "bolt://127.0.0.1:7687"
)

NEO4J_USERNAME = os.getenv(
    "NEO4J_USERNAME",
    "neo4j"
)

NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

NEO4J_DATABASE = os.getenv(
    "NEO4J_DATABASE",
    "neo4j"
)

_driver = None


def get_driver():

    global _driver

    if _driver is None:

        if not NEO4J_PASSWORD:
            raise RuntimeError(
                "NEO4J_PASSWORD is not configured. "
                "Set it in your PowerShell environment."
            )

        _driver = GraphDatabase.driver(
            NEO4J_URI,
            auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
        )

        _driver.verify_connectivity()

        print("Connected to Neo4j successfully.")

    return _driver


def close_driver():

    global _driver

    if _driver is not None:
        _driver.close()
        _driver = None


# ============================================================
# DYNAMIC QUERY TERM EXTRACTION
# ============================================================

def extract_query_terms(query):

    """
    Extract terms from the user's question dynamically.

    No predefined medical symptom or disease vocabulary.
    """

    return list({
        word.lower().strip(".,?!:;()[]{}\"'")
        for word in query.split()
        if len(word.strip(".,?!:;()[]{}\"'")) >= 4
    })


# ============================================================
# SEARCH MEDICAL CONCEPTS
# ============================================================

def search_entities(query, limit=10):

    terms = extract_query_terms(query)

    if not terms:
        return []

    cypher = """
    MATCH (n)
    WHERE
        (n:MedicalGraphEntity OR n:OntologyConcept)
        AND any(
            term IN $terms
            WHERE toLower(
                coalesce(n.name, n.canonical_name, '')
            ) CONTAINS term
        )

    RETURN
        n.id AS id,
        coalesce(n.name, n.canonical_name) AS name,
        labels(n) AS labels,
        coalesce(n.ontology_class, n.type, n.node_type) AS concept_type

    LIMIT $limit
    """

    with get_driver().session(
        database=NEO4J_DATABASE
    ) as session:

        records = session.run(
            cypher,
            terms=terms,
            limit=limit
        )

        return [dict(record) for record in records]


def find_entity(query):

    results = search_entities(query, limit=20)

    if not results:
        return None

    query_lower = query.lower().strip()

    # Prefer exact matches.
    for entity in results:

        if entity["name"].lower() == query_lower:
            return entity

    return results[0]


# ============================================================
# RETRIEVE CONCEPTS MENTIONED BY DOCUMENT CHUNKS
# ============================================================

def get_chunk_concepts(chunk_ids):

    if not chunk_ids:
        return []

    cypher = """
    MATCH (chunk:MedicalGraphEntity)-[:MENTIONS]->(
        concept:MedicalGraphEntity
    )

    WHERE chunk.id IN $chunk_ids
      AND chunk.node_type = 'DocumentChunk'

    RETURN DISTINCT
        concept.id AS id,
        concept.name AS name,
        labels(concept) AS labels,
        concept.node_type AS node_type
    """

    with get_driver().session(
        database=NEO4J_DATABASE
    ) as session:

        records = session.run(
            cypher,
            chunk_ids=chunk_ids
        )

        return [dict(record) for record in records]


# ============================================================
# FOLLOW EXACT IDENTITY MAPPINGS
# ============================================================

def get_identity_mappings(concept_ids):

    if not concept_ids:
        return []

    cypher = """
    MATCH (old:MedicalGraphEntity)-[r:SAME_AS]-(new:OntologyConcept)

    WHERE old.id IN $concept_ids

    RETURN
        old.id AS original_id,
        old.name AS original_name,
        new.id AS ontology_id,
        new.name AS ontology_name,
        properties(r) AS mapping_properties
    """

    with get_driver().session(
        database=NEO4J_DATABASE
    ) as session:

        records = session.run(
            cypher,
            concept_ids=concept_ids
        )

        return [dict(record) for record in records]


# ============================================================
# RETRIEVE MEDICAL RELATIONSHIPS
# ============================================================

def get_medical_relationships(ontology_ids):

    if not ontology_ids:
        return []

    cypher = """
    MATCH (a:OntologyConcept)-[r:SEMANTIC_RELATION]-(b:OntologyConcept)

    WHERE a.id IN $ontology_ids

    RETURN DISTINCT
        a.id AS source_id,
        a.name AS source_name,
        b.id AS target_id,
        b.name AS target_name,
        r.relation_type AS relation_type,
        r.confidence AS confidence,
        r.validation_status AS validation_status,
        properties(r) AS relationship_properties
    """

    with get_driver().session(
        database=NEO4J_DATABASE
    ) as session:

        records = session.run(
            cypher,
            ontology_ids=ontology_ids
        )

        return [dict(record) for record in records]


# ============================================================
# GET RELATED ENTITIES
# ============================================================

def get_related(node_id):

    cypher = """
    MATCH (n {id: $node_id})-[r]-(other)

    WHERE other.id IS NOT NULL

    RETURN
        other.id AS id,
        coalesce(other.name, other.canonical_name) AS entity,
        labels(other) AS labels,
        type(r) AS relationship,
        coalesce(r.relation_type, type(r)) AS relation_type,
        properties(r) AS properties
    """

    with get_driver().session(
        database=NEO4J_DATABASE
    ) as session:

        records = session.run(
            cypher,
            node_id=node_id
        )

        return [dict(record) for record in records]


# ============================================================
# COMPLETE GRAPH RETRIEVAL
# ============================================================

def graph_search(
    query,
    chunk_ids=None,
    max_concepts=30
):

    """
    Retrieve graph context using:

    1. Concepts matching the user's question.
    2. Concepts mentioned by retrieved FAISS chunks.
    3. Exact SAME_AS identity mappings.
    4. Medical relationship candidates.

    Semantic relationships retain their validation status.
    """

    chunk_ids = chunk_ids or []

    # A. Concepts matching the question.
    matched_entities = search_entities(
        query,
        limit=max_concepts
    )

    # B. Concepts connected to retrieved document chunks.
    mentioned_concepts = get_chunk_concepts(
        chunk_ids
    )

    # C. Combine concept IDs.
    all_concepts = {}

    for concept in matched_entities + mentioned_concepts:

        if concept.get("id"):
            all_concepts[concept["id"]] = concept

    concept_ids = list(all_concepts.keys())

    # D. Exact identity mappings.
    identity_mappings = get_identity_mappings(
        concept_ids
    )

    ontology_ids = {
        mapping["ontology_id"]
        for mapping in identity_mappings
        if mapping.get("ontology_id")
    }

    # Include ontology concepts directly matched by the question.
    for entity in matched_entities:

        if "OntologyConcept" in entity.get("labels", []):
            ontology_ids.add(entity["id"])

    # E. Retrieve connected medical relationships.
    relationships = get_medical_relationships(
        list(ontology_ids)
    )

    return {
        "matched_entities": matched_entities,
        "mentioned_concepts": mentioned_concepts,
        "identity_mappings": identity_mappings,
        "medical_relationships": relationships
    }


# ============================================================
# BACKWARD-COMPATIBLE GRAPH CONTEXT FUNCTION
# ============================================================

def get_graph_context(query, chunk_ids=None):

    return graph_search(
        query,
        chunk_ids=chunk_ids
    )


# ============================================================
# TEST MODE
# ============================================================

if __name__ == "__main__":

    try:

        print("\nMedical Neo4j Graph Search")
        print("Type 'exit' to quit.")

        while True:

            query = input("\nSearch: ").strip()

            if query.lower() == "exit":
                break

            result = graph_search(query)

            print("\nMATCHED ENTITIES")

            for entity in result["matched_entities"]:
                print(
                    entity["name"],
                    entity["labels"]
                )

            print("\nIDENTITY MAPPINGS")

            for mapping in result["identity_mappings"]:
                print(
                    mapping["original_name"],
                    "->",
                    mapping["ontology_name"]
                )

            print("\nMEDICAL RELATIONSHIPS")

            for relation in result["medical_relationships"]:
                print(
                    relation["source_name"],
                    relation["relation_type"],
                    relation["target_name"],
                    "| Status:",
                    relation["validation_status"]
                )

    finally:
        close_driver()
