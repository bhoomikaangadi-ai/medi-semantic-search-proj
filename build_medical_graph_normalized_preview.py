import json
from pathlib import Path
from collections import Counter

base = Path(__file__).resolve().parent

graph_path = base / "medical_knowledge_graph_enriched_preview.json"
review_path = base / "medical_graph_relationship_decision_review.json"

graph = json.loads(graph_path.read_text(encoding="utf-8-sig"))
reviews = json.loads(review_path.read_text(encoding="utf-8-sig"))

nodes = {
    str(n.get("id") or n.get("cui")): n
    for n in graph.get("nodes", [])
}

review_by_id = {
    str(item["edge_id"]): item
    for item in reviews
}

included_statuses = {"KEEP", "MAP", "MAP_REVERSE"}
normalized_edges = []
excluded_edges = []
status_counts = Counter()

for edge in graph.get("edges", []):
    edge_id = str(edge.get("id", ""))
    decision = review_by_id.get(edge_id)

    if decision is None:
        excluded_edges.append({
            "original_edge": edge,
            "decision": "UNREVIEWED",
            "reason": "No matching relationship review decision.",
        })
        continue

    status = decision["decision"]
    status_counts[status] += 1

    if status not in included_statuses:
        excluded_edges.append({
            "original_edge": edge,
            "decision": status,
            "proposed_relation": decision.get("proposed_relation", ""),
            "reason": decision.get("reason", ""),
        })
        continue

    source_id = str(edge.get("source"))
    target_id = str(edge.get("target"))
    relation = edge.get("relation")

    if status == "MAP":
        relation = decision["proposed_relation"]

    elif status == "MAP_REVERSE":
        source_id, target_id = target_id, source_id
        relation = decision["proposed_relation"]

    if source_id not in nodes or target_id not in nodes:
        excluded_edges.append({
            "original_edge": edge,
            "decision": "REJECT_MISSING_NODE",
            "reason": "Normalized edge endpoint is missing from graph nodes.",
        })
        continue

    normalized = dict(edge)
    normalized["id"] = f"preview_{edge_id}"
    normalized["source"] = source_id
    normalized["target"] = target_id
    normalized["relation"] = relation
    normalized["original_edge_id"] = edge_id
    normalized["normalization_decision"] = status
    normalized["medical_validation_status"] = "UNVALIDATED_CANDIDATE"
    normalized["normalization_reason"] = decision.get("reason", "")

    normalized_edges.append(normalized)

preview = dict(graph)
preview["edges"] = normalized_edges

preview.setdefault("metadata", {})
preview["metadata"]["relationship_normalization_note"] = (
    "Only KEEP, MAP, and MAP_REVERSE candidates from the relationship "
    "decision review are included. Mappings are provisional and do not "
    "represent medical validation. Rejected and unresolved candidates "
    "are preserved in a separate review report."
)

preview["preview_statistics"] = {
    "original_edge_count": len(graph.get("edges", [])),
    "normalized_edge_count": len(normalized_edges),
    "excluded_edge_count": len(excluded_edges),
    "relation_counts": dict(Counter(
        edge["relation"] for edge in normalized_edges
    )),
    "included_decision_counts": dict(Counter(
        edge["normalization_decision"] for edge in normalized_edges
    )),
    "all_included_edges_unvalidated": True,
}

# Update the preview's edge statistics without changing the original graph.
preview.setdefault("statistics", {})
preview["statistics"]["total_edges"] = len(normalized_edges)
preview["statistics"]["relation_counts"] = dict(Counter(
    edge["relation"] for edge in normalized_edges
))

preview_path = base / "medical_knowledge_graph_normalized_preview.json"
excluded_path = base / "medical_graph_excluded_relationships.json"

preview_path.write_text(
    json.dumps(preview, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

excluded_path.write_text(
    json.dumps(excluded_edges, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print("NORMALIZED GRAPH PREVIEW")
print("========================")
print("Original edges:", len(graph.get("edges", [])))
print("Included edges:", len(normalized_edges))
print("Excluded/unresolved edges:", len(excluded_edges))

print("\nIncluded decisions:")
for status, count in sorted(Counter(
    e["normalization_decision"] for e in normalized_edges
).items()):
    print(f"{status}: {count}")

print("\nNormalized relation counts:")
for relation, count in sorted(Counter(
    e["relation"] for e in normalized_edges
).items()):
    print(f"{relation}: {count}")

print("\nPreview:", preview_path.name)
print("Excluded report:", excluded_path.name)
print("All included edges remain unvalidated candidates.")
print("Original graph and ontology were not modified.")
