import json
from pathlib import Path
from collections import Counter

base = Path(__file__).resolve().parent

graph_path = base / "medical_knowledge_graph.json"
metadata_path = base / "medical_graph_umls_metadata_report.json"
review_path = base / "medical_graph_recovered_node_classification_review.json"

graph = json.loads(graph_path.read_text(encoding="utf-8-sig"))
metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
reviews = json.loads(review_path.read_text(encoding="utf-8-sig"))

metadata_by_cui = {
    str(item["cui"]): item
    for item in metadata["results"]
}
review_by_cui = {
    str(item["cui"]): item
    for item in reviews
}

enriched = 0
status_counts = Counter()

for node in graph.get("nodes", []):
    cui = str(node.get("cui") or node.get("id") or "").strip()

    if cui not in metadata_by_cui:
        continue

    umls = metadata_by_cui[cui]
    review = review_by_cui.get(cui, {})

    # Preserve the graph's existing ontology_class.
    node["umls_metadata"] = {
        "cui": cui,
        "canonical_name": umls.get("umls_canonical_name"),
        "semantic_types": umls.get("umls_semantic_types", []),
        "definition": umls.get("umls_definition", ""),
        "source": "Local SciSpacy UMLS knowledge base",
    }

    node["classification_review"] = {
        "proposed_class": review.get("suggested_project_class", "Unclassified"),
        "status": review.get("decision_status", "REVIEW"),
        "reason": review.get("reason", ""),
        "approved": False,
    }

    status_counts[node["classification_review"]["status"]] += 1
    enriched += 1

graph.setdefault("metadata", {})
graph["metadata"]["enrichment_note"] = (
    "This is a non-production enriched preview. Recovered nodes contain "
    "UMLS semantic types and definitions, plus unapproved proposed "
    "project classifications. Existing ontology_class values were preserved. "
    "Manual review and schema approval are required before production use."
)

graph["metadata"]["source_graph"] = graph_path.name
graph["metadata"]["umls_metadata_source"] = metadata_path.name
graph["metadata"]["classification_review_source"] = review_path.name

graph["enrichment_statistics"] = {
    "recovered_nodes_enriched": enriched,
    "umls_matches": metadata.get("umls_matches", 0),
    "proposed_classifications_approved": 0,
    "classification_status_counts": dict(status_counts),
}

output = base / "medical_knowledge_graph_enriched_preview.json"
output.write_text(
    json.dumps(graph, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print("ENRICHED GRAPH PREVIEW CREATED")
print("==============================")
print("Nodes enriched:", enriched)
print("Total graph nodes:", len(graph.get("nodes", [])))
print("Total graph edges:", len(graph.get("edges", [])))
print("\nClassification review statuses:")
for status, count in sorted(status_counts.items()):
    print(f"{status}: {count}")

print("\nOutput:", output.name)
print("Original graph and ontology were not modified.")
