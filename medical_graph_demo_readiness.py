import json
from pathlib import Path
from collections import Counter

base = Path(__file__).resolve().parent

graph = json.loads(
    (base / "medical_knowledge_graph_normalized_preview.json").read_text(encoding="utf-8-sig")
)
schema = json.loads(
    (base / "ontology_schema.json").read_text(encoding="utf-8-sig")
)

classes = schema.get("entity_classes", {})
allowed_relations = set(schema.get("relationship_types", []))

nodes = graph.get("nodes", [])
edges = graph.get("edges", [])

node_ids = {
    str(n.get("id") or n.get("cui"))
    for n in nodes
}

checks = {
    "all_relationship_types_supported": all(
        e.get("relation") in allowed_relations for e in edges
    ),
    "all_edge_endpoints_exist": all(
        str(e.get("source")) in node_ids
        and str(e.get("target")) in node_ids
        for e in edges
    ),
    "all_edges_have_evidence": all(
        bool(e.get("evidence")) for e in edges
    ),
    "all_edges_marked_unvalidated": all(
        e.get("medical_validation_status") == "UNVALIDATED_CANDIDATE"
        for e in edges
    ),
    "all_recovered_nodes_have_umls_metadata": all(
        bool(n.get("umls_metadata"))
        for n in nodes
        if n.get("requires_entity_validation")
        or n.get("node_origin") == "medical_relations"
    ),
    "all_recovered_classifications_unapproved": all(
        n.get("classification_review", {}).get("approved") is False
        for n in nodes
        if n.get("classification_review")
    ),
}

unsupported = Counter(
    e.get("relation", "")
    for e in edges
    if e.get("relation") not in allowed_relations
)

missing_endpoints = [
    e.get("id")
    for e in edges
    if str(e.get("source")) not in node_ids
    or str(e.get("target")) not in node_ids
]

missing_evidence = [
    e.get("id") for e in edges if not e.get("evidence")
]

class_counts = Counter(n.get("ontology_class", "Unknown") for n in nodes)
unknown_classes = {
    name: count for name, count in class_counts.items()
    if name not in classes
}

report = {
    "graph_file": "medical_knowledge_graph_normalized_preview.json",
    "canonical_schema_file": "ontology_schema.json",
    "total_nodes": len(nodes),
    "total_edges": len(edges),
    "checks": checks,
    "passed_checks": sum(checks.values()),
    "total_checks": len(checks),
    "unsupported_relationships": dict(unsupported),
    "missing_endpoint_edge_ids": missing_endpoints,
    "missing_evidence_edge_ids": missing_evidence,
    "node_classes_not_in_schema": unknown_classes,
    "relation_counts": dict(Counter(e.get("relation") for e in edges)),
    "production_warning": (
        "This graph is a demonstration preview. Relationships are unvalidated "
        "candidates and recovered-node classifications remain unapproved."
    ),
}

out = base / "medical_graph_demo_readiness_report.json"
out.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("MEDICAL GRAPH DEMO READINESS")
print("============================")
print(f"Nodes: {len(nodes)}")
print(f"Edges: {len(edges)}")
print(f"Checks passed: {report['passed_checks']}/{report['total_checks']}")

for name, passed in checks.items():
    print(f"{'PASS' if passed else 'REVIEW'}: {name}")

print("\nNode classes not in canonical schema:")
for name, count in unknown_classes.items():
    print(f"{name}: {count}")

print("\nRelation counts:")
for name, count in report["relation_counts"].items():
    print(f"{name}: {count}")

print("\nReport:", out.name)
print("\nReminder: passing structural checks does not establish medical validity.")
