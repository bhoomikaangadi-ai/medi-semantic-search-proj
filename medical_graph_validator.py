
import csv
import json
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent

GRAPH_FILE = BASE_DIR / "medical_knowledge_graph.json"
SCHEMA_FILE = BASE_DIR / "ontology_schema.json"
ENTITIES_FILE = BASE_DIR / "ontology_entities.json"

JSON_REPORT = BASE_DIR / "medical_graph_validation_report.json"
CSV_REPORT = BASE_DIR / "medical_graph_validation_report.csv"


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_list(data, key):
    value = data.get(key, [])
    return value if isinstance(value, list) else []


def add_finding(findings, severity, category, item_id, message, recommendation):
    findings.append({
        "severity": severity,
        "category": category,
        "item_id": str(item_id),
        "message": message,
        "recommendation": recommendation,
    })


def main():
    print("=" * 65)
    print("MEDICAL GRAPH VALIDATOR")
    print("=" * 65)

    graph = load_json(GRAPH_FILE)
    schema = load_json(SCHEMA_FILE)
    entity_data = load_json(ENTITIES_FILE)

    nodes = get_list(graph, "nodes")
    edges = get_list(graph, "edges")
    inventory = get_list(entity_data, "entities")

    allowed_relations = set(
        schema.get("relationship_types", [])
    )

    entity_classes = schema.get("entity_classes", {})

    class_to_types = {}
    for class_name, definition in entity_classes.items():
        if isinstance(definition, dict):
            types = definition.get("semantic_types", [])
        else:
            types = definition

        class_to_types[class_name] = {
            str(item) for item in (types or [])
        }

    valid_classes = set(class_to_types)

    inventory_by_cui = {
        str(item.get("cui")): item
        for item in inventory
        if item.get("cui")
    }

    nodes_by_cui = {
        str(node.get("cui") or node.get("id")): node
        for node in nodes
        if node.get("cui") or node.get("id")
    }

    findings = []
    severity_counts = Counter()
    category_counts = Counter()

    # --------------------------------------------------------
    # NODE VALIDATION
    # --------------------------------------------------------

    for node in nodes:
        cui = str(node.get("cui") or node.get("id") or "UNKNOWN")
        name = node.get("canonical_name") or node.get("name") or cui
        ontology_class = node.get("ontology_class") or "Unknown"
        semantic_types = {
            str(item) for item in (node.get("semantic_types") or [])
        }

        if not semantic_types:
            add_finding(
                findings,
                "REVIEW",
                "MISSING_SEMANTIC_TYPES",
                cui,
                f"{name}: semantic types are missing.",
                "Recover UMLS metadata using the CUI.",
            )

        if ontology_class == "Unknown":
            add_finding(
                findings,
                "REVIEW",
                "UNKNOWN_ENTITY_CLASS",
                cui,
                f"{name}: ontology class is Unknown.",
                "Review the UMLS definition and semantic types.",
            )
        elif ontology_class not in valid_classes:
            add_finding(
                findings,
                "REVIEW",
                "CLASS_NOT_IN_SCHEMA",
                cui,
                f"{name}: class '{ontology_class}' is absent from the schema.",
                "Review the class or formally add it to the ontology schema.",
            )

        expected_types = class_to_types.get(ontology_class)

        if expected_types and semantic_types:
            if not semantic_types.intersection(expected_types):
                add_finding(
                    findings,
                    "REVIEW",
                    "SEMANTIC_TYPE_CLASS_MISMATCH",
                    cui,
                    (
                        f"{name}: class '{ontology_class}' expects "
                        f"{sorted(expected_types)}, but node has "
                        f"{sorted(semantic_types)}."
                    ),
                    "Review the entity class against its UMLS semantic types.",
                )

        original = inventory_by_cui.get(cui)

        if original:
            original_class = original.get("ontology_class")

            if (
                original_class
                and ontology_class
                and original_class != ontology_class
            ):
                add_finding(
                    findings,
                    "REVIEW",
                    "GRAPH_INVENTORY_CLASS_CONFLICT",
                    cui,
                    (
                        f"{name}: graph class '{ontology_class}' differs "
                        f"from inventory class '{original_class}'."
                    ),
                    "Inspect CLASS_OVERRIDES and the original entity mapping.",
                )

    # --------------------------------------------------------
    # EDGE VALIDATION
    # --------------------------------------------------------

    seen_edges = set()

    for edge in edges:
        edge_id = edge.get("id", "UNKNOWN")
        source = str(edge.get("source") or "")
        target = str(edge.get("target") or "")
        relation = str(edge.get("relation") or "").strip().upper()

        if not source or not target or not relation:
            add_finding(
                findings,
                "ERROR",
                "EDGE_MISSING_FIELDS",
                edge_id,
                "Relationship is missing source, target, or relation.",
                "Inspect the original relationship record.",
            )
            continue

        if relation not in allowed_relations:
            add_finding(
                findings,
                "ERROR",
                "UNSUPPORTED_RELATION",
                edge_id,
                f"Relationship type '{relation}' is absent from ontology_schema.json.",
                "Review the relation and standardize it against the canonical schema.",
            )

        if source not in nodes_by_cui:
            add_finding(
                findings,
                "ERROR",
                "MISSING_SOURCE_NODE",
                edge_id,
                f"Source node '{source}' does not exist in the graph.",
                "Recover or correct the source entity.",
            )

        if target not in nodes_by_cui:
            add_finding(
                findings,
                "ERROR",
                "MISSING_TARGET_NODE",
                edge_id,
                f"Target node '{target}' does not exist in the graph.",
                "Recover or correct the target entity.",
            )

        key = (source, relation, target)

        if key in seen_edges:
            add_finding(
                findings,
                "REVIEW",
                "DUPLICATE_EDGE",
                edge_id,
                f"Duplicate relationship: {source} -> {relation} -> {target}.",
                "Review duplicate edge records.",
            )

        seen_edges.add(key)

        evidence_list = edge.get("evidence") or []

        if not evidence_list:
            add_finding(
                findings,
                "ERROR",
                "MISSING_EVIDENCE",
                edge_id,
                "Relationship has no supporting evidence.",
                "Recover supporting evidence before using this edge.",
            )
        else:
            for index, evidence in enumerate(evidence_list):
                sentence = str(evidence.get("sentence") or "").strip()
                phrase = str(evidence.get("phrase") or "").strip()

                if not sentence:
                    add_finding(
                        findings,
                        "REVIEW",
                        "EMPTY_EVIDENCE_SENTENCE",
                        f"{edge_id}::evidence::{index}",
                        "Evidence record has no sentence.",
                        "Inspect the original source chunk.",
                    )

                if not phrase:
                    add_finding(
                        findings,
                        "REVIEW",
                        "EMPTY_EVIDENCE_PHRASE",
                        f"{edge_id}::evidence::{index}",
                        "Evidence record has no extracted relationship phrase.",
                        "Review the relationship extraction result.",
                    )

        if edge.get("confidence") is None:
            add_finding(
                findings,
                "REVIEW",
                "MISSING_EDGE_CONFIDENCE",
                edge_id,
                "Edge has no stored confidence score.",
                "Review entity-linking scores and evidence quality.",
            )

    # --------------------------------------------------------
    # REPORTS
    # --------------------------------------------------------

    for finding in findings:
        severity_counts[finding["severity"]] += 1
        category_counts[finding["category"]] += 1

    report = {
        "project": "Medical Graph RAG",
        "validation_scope": "Read-only structural and taxonomy validation",
        "graph_file": GRAPH_FILE.name,
        "schema_file": SCHEMA_FILE.name,
        "entity_inventory_file": ENTITIES_FILE.name,
        "statistics": {
            "total_nodes": len(nodes),
            "total_edges": len(edges),
            "total_findings": len(findings),
            "severity_counts": dict(severity_counts),
            "category_counts": dict(category_counts),
        },
        "findings": findings,
        "limitations": [
            "This validator does not establish medical truth.",
            "Relationship direction requires semantic and evidence review.",
            "Missing UMLS semantic types require metadata recovery.",
            "Passing structural validation does not imply clinical approval.",
        ],
    }

    with open(JSON_REPORT, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    fields = [
        "severity",
        "category",
        "item_id",
        "message",
        "recommendation",
    ]

    with open(CSV_REPORT, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(findings)

    print("\nGraph nodes:", len(nodes))
    print("Graph edges:", len(edges))
    print("Total findings:", len(findings))

    print("\nSeverity summary:")
    for name, count in sorted(severity_counts.items()):
        print(f"  {name}: {count}")

    print("\nFinding categories:")
    for name, count in sorted(category_counts.items()):
        print(f"  {name}: {count}")

    print("\nReports generated:")
    print(JSON_REPORT)
    print(CSV_REPORT)
    print("\nOriginal graph and ontology files were not modified.")
    print("=" * 65)


if __name__ == "__main__":
    main()
