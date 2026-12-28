import json
import csv
from pathlib import Path

BASE = Path(__file__).resolve().parent
GRAPH_FILE = BASE / "medical_knowledge_graph.json"
DIAGNOSTIC_FILE = BASE / "umls_linking_diagnostic.py"

print("Loading existing graph...")
graph = json.loads(GRAPH_FILE.read_text(encoding="utf-8-sig"))
nodes = graph.get("nodes", [])

recovered = [
    node for node in nodes
    if node.get("requires_entity_validation")
    or node.get("node_origin") == "medical_relations"
]

print(f"Recovered nodes to inspect: {len(recovered)}")

print("Initializing existing local UMLS linker...")
source = DIAGNOSTIC_FILE.read_text(encoding="utf-8-sig")
marker = "for mention in TEST_MENTIONS:"
if marker not in source:
    raise RuntimeError("Could not locate diagnostic test-loop boundary.")

namespace = {"__name__": "umls_metadata_recovery"}
exec(compile(source.split(marker, 1)[0], str(DIAGNOSTIC_FILE), "exec"), namespace)

linker = namespace["linker"]
kb = linker.kb

results = []

for node in recovered:
    cui = str(node.get("cui") or node.get("id") or "").strip()
    entity = kb.cui_to_entity.get(cui)

    if entity is None:
        results.append({
            "cui": cui,
            "graph_name": node.get("name", ""),
            "umls_found": False,
            "umls_canonical_name": "",
            "umls_semantic_types": [],
            "umls_definition": "",
            "umls_aliases": [],
        })
        continue

    types = list(getattr(entity, "types", []) or [])
    aliases = list(getattr(entity, "aliases", []) or [])
    definition = getattr(entity, "definition", None)

    results.append({
        "cui": cui,
        "graph_name": node.get("name", ""),
        "umls_found": True,
        "umls_canonical_name": getattr(entity, "canonical_name", "") or "",
        "umls_semantic_types": types,
        "umls_definition": definition or "",
        "umls_aliases": aliases,
    })

found = sum(item["umls_found"] for item in results)
missing = len(results) - found

report = {
    "description": "Read-only UMLS metadata recovery report for recovered graph nodes.",
    "source_graph": GRAPH_FILE.name,
    "total_recovered_nodes": len(results),
    "umls_matches": found,
    "umls_missing": missing,
    "results": results,
}

json_path = BASE / "medical_graph_umls_metadata_report.json"
csv_path = BASE / "medical_graph_umls_metadata_report.csv"

json_path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "cui", "graph_name", "umls_found",
            "umls_canonical_name", "umls_semantic_types",
            "umls_definition", "umls_aliases",
        ],
    )
    writer.writeheader()
    for item in results:
        row = item.copy()
        row["umls_semantic_types"] = "; ".join(row["umls_semantic_types"])
        row["umls_aliases"] = "; ".join(row["umls_aliases"])
        writer.writerow(row)

print("\nUMLS METADATA RECOVERY SUMMARY")
print("==============================")
print("Recovered nodes:", len(results))
print("UMLS matches:", found)
print("UMLS missing:", missing)
print("JSON report:", json_path.name)
print("CSV report:", csv_path.name)
print("\nFirst recovered-node results:")
for item in results[:10]:
    print(
        item["cui"], "|",
        item["graph_name"], "|",
        item["umls_semantic_types"], "|",
        "FOUND" if item["umls_found"] else "NOT FOUND",
    )

print("\nOriginal graph and ontology were not modified.")
