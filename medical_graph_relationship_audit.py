import json
import csv
from pathlib import Path
from collections import Counter

base = Path(__file__).resolve().parent
path = base / "medical_knowledge_graph_enriched_preview.json"
graph = json.loads(path.read_text(encoding="utf-8-sig"))

nodes = {
    str(n.get("id") or n.get("cui")): n
    for n in graph.get("nodes", [])
}

rows = []
for edge in graph.get("edges", []):
    source = nodes.get(str(edge.get("source")), {})
    target = nodes.get(str(edge.get("target")), {})
    evidence_list = edge.get("evidence") or []

    if not evidence_list:
        evidence_list = [{}]

    for evidence in evidence_list:
        rows.append({
            "edge_id": edge.get("id", ""),
            "source_cui": edge.get("source", ""),
            "source_name": source.get("name", ""),
            "source_class": source.get("ontology_class", ""),
            "relation": edge.get("relation", ""),
            "target_cui": edge.get("target", ""),
            "target_name": target.get("name", ""),
            "target_class": target.get("ontology_class", ""),
            "phrase": evidence.get("phrase", ""),
            "sentence": evidence.get("sentence", ""),
            "chunk_id": evidence.get("chunk_id", ""),
            "confidence": edge.get("confidence", ""),
        })

out = base / "medical_graph_relationship_audit.csv"
with out.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print("RELATIONSHIP AUDIT")
print("==================")
print("Unique graph edges:", len(graph.get("edges", [])))
print("Evidence rows:", len(rows))
print("\nRelation counts:")
for relation, count in Counter(
    e.get("relation", "") for e in graph.get("edges", [])
).most_common():
    print(f"{relation}: {count}")

print("\nEDGE DETAILS")
print("============")
for edge in graph.get("edges", []):
    source = nodes.get(str(edge.get("source")), {})
    target = nodes.get(str(edge.get("target")), {})
    evidence = edge.get("evidence") or [{}]
    print(
        f"\n{source.get('name', edge.get('source'))}"
        f" [{source.get('ontology_class', 'Unknown')}]"
        f" --{edge.get('relation')}--> "
        f"{target.get('name', edge.get('target'))}"
        f" [{target.get('ontology_class', 'Unknown')}]"
    )
    for item in evidence[:2]:
        print("  Phrase:", item.get("phrase", ""))
        print("  Sentence:", item.get("sentence", ""))

print("\nCSV report:", out.name)
print("Original graph and ontology were not modified.")
