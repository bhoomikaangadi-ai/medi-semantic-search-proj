"""Read-only, dynamic Neo4j medical graph retrieval."""
import os
import re
from neo4j import GraphDatabase

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", os.getenv("NEO4J_USER", "neo4j"))
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")
_driver = None

# Generic language stopwords only; no medical terms or symptoms are hardcoded.
_STOP = set("""
a an and are as at be been being by can could describe do does for from
give has have how i in is it list me of on or please show tell that the
their them there these this those to was what when where which who why
with would your
""".split())


def get_driver():
    global _driver
    if _driver is None:
        if not NEO4J_PASSWORD:
            raise RuntimeError(
                "NEO4J_PASSWORD is not set. Set it in this PowerShell session."
            )
        _driver = GraphDatabase.driver(
            NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
        )
        _driver.verify_connectivity()
        print("Connected to Neo4j successfully.")
    return _driver


def close_driver():
    global _driver
    if _driver is not None:
        _driver.close()
        _driver = None


def _read(cypher, **params):
    with get_driver().session(database=NEO4J_DATABASE) as session:
        return [r.data() for r in session.run(cypher, **params)]


def extract_query_terms(query):
    words = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", query.lower())
    return list(dict.fromkeys(
        w for w in words if len(w) >= 3 and w not in _STOP
    ))


def search_entities(query, limit=20):
    terms = extract_query_terms(query)
    if not terms:
        return []
    return _read("""
        MATCH (n)
        WHERE (n:MedicalGraphEntity OR n:OntologyConcept)
          AND coalesce(n.node_type, '') <> 'DocumentChunk'
          AND any(term IN $terms WHERE
              toLower(coalesce(n.name, n.canonical_name, '')) CONTAINS term)
        WITH n, size([term IN $terms WHERE
              toLower(coalesce(n.name, n.canonical_name, '')) CONTAINS term])
              AS matched_terms
        RETURN n.id AS id,
               coalesce(n.name, n.canonical_name, '') AS name,
               labels(n) AS labels,
               coalesce(n.ontology_class, n.node_type, 'Unknown') AS concept_type,
               matched_terms
        ORDER BY matched_terms DESC, size(name) ASC
        LIMIT $limit
    """, terms=terms, limit=max(1, int(limit)))


def find_entity(query):
    rows = search_entities(query, limit=20)
    if not rows:
        return None
    q = query.strip().lower()
    return next((x for x in rows if x["name"].lower() == q), rows[0])


def get_chunk_concepts(chunk_ids):
    if not chunk_ids:
        return []
    return _read("""
        MATCH (chunk:MedicalGraphEntity)-[:MENTIONS]->(concept:MedicalGraphEntity)
        WHERE chunk.id IN $chunk_ids AND chunk.node_type = 'DocumentChunk'
        RETURN DISTINCT concept.id AS id,
               coalesce(concept.name, concept.canonical_name, '') AS name,
               labels(concept) AS labels,
               concept.node_type AS node_type
    """, chunk_ids=list(dict.fromkeys(chunk_ids)))

def get_medical_relationships(ontology_ids, limit=50):
    if not ontology_ids:
        return []
    return _read("""
        MATCH (a:OntologyConcept)-[r:SEMANTIC_RELATION]-(b:OntologyConcept)
        WHERE a.id IN $ontology_ids
        RETURN DISTINCT a.id AS source_id,
               coalesce(a.name, a.canonical_name, '') AS source_name,
               b.id AS target_id,
               coalesce(b.name, b.canonical_name, '') AS target_name,
               coalesce(r.relation_type, type(r)) AS relation_type,
               r.confidence AS confidence,
               r.validation_status AS validation_status,
               properties(r) AS relationship_properties
        LIMIT $limit
    """, ontology_ids=list(dict.fromkeys(ontology_ids)), limit=max(1, int(limit)))


def get_related(node_id):
    return _read("""
        MATCH (n {id: $node_id})-[r]-(other)
        WHERE other.id IS NOT NULL
        RETURN DISTINCT other.id AS id,
               coalesce(other.name, other.canonical_name, '') AS entity,
               labels(other) AS labels,
               type(r) AS relationship,
               coalesce(r.relation_type, type(r)) AS relation_type,
               r.validation_status AS validation_status,
               properties(r) AS properties
    """, node_id=node_id)


def graph_search(query, chunk_ids=None, max_concepts=30,
                 evidence_limit=25, relationship_limit=50):
    """Question concepts + FAISS chunk concepts -> SAME_AS -> evidence + relations."""
    chunk_ids = chunk_ids or []
    matched = search_entities(query, limit=max_concepts)
    from_chunks = get_chunk_concepts(chunk_ids)

    by_id = {}
    for concept in matched + from_chunks:
        if concept.get("id"):
            by_id[concept["id"]] = concept
    concept_ids = list(by_id)

    mappings = get_identity_mappings(concept_ids)
    ontology_ids = {
        x["id"] for x in matched
        if x.get("id") and "OntologyConcept" in x.get("labels", [])
    }
    ontology_ids.update(
        x["ontology_id"] for x in mappings if x.get("ontology_id")
    )

    # Include original concept IDs represented by mappings, too.
    evidence_ids = concept_ids + [
        x["original_id"] for x in mappings if x.get("original_id")
    ]
    evidence = get_evidence_chunks(evidence_ids, limit=evidence_limit)

    # De-duplicate chunks while retaining their provenance.
    evidence_by_id = {}
    for item in evidence:
        if item.get("chunk_id"):
            evidence_by_id[item["chunk_id"]] = item

    relationships = get_medical_relationships(
        list(ontology_ids), limit=relationship_limit
    )
    return {
        "matched_entities": matched,
        "mentioned_concepts": from_chunks,
        "identity_mappings": mappings,
        "evidence_chunks": list(evidence_by_id.values()),
        "medical_relationships": relationships,
    }


def get_graph_context(query, chunk_ids=None):
    return graph_search(query, chunk_ids=chunk_ids)


if __name__ == "__main__":
    try:
        print("Medical Neo4j Graph Search (type exit to quit)")
        while True:
            q = input("\nSearch: ").strip()
            if q.lower() in {"exit", "quit"}:
                break
            if not q:
                continue
            result = graph_search(q)
            print("\nMATCHED CONCEPTS")
            for x in result["matched_entities"]:
                print(x["name"], x["labels"], x["concept_type"])
            print("\nIDENTITY MAPPINGS")
            for x in result["identity_mappings"]:
                print(x["original_name"], "->", x["ontology_name"],
                      x["mapping_properties"])
            print("\nDOCUMENT EVIDENCE")
            for x in result["evidence_chunks"]:
                print("\n", x["chunk_id"], x["document"], x["document_path"])
                print((x.get("text") or "")[:1200])
            print("\nRELATIONSHIP CANDIDATES")
            for x in result["medical_relationships"]:
                print(x["source_name"], x["relation_type"], x["target_name"],
                      "| status:", x["validation_status"])
    finally:
        close_driver()
