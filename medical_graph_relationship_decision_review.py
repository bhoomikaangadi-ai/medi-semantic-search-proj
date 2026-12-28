import json
import csv
from pathlib import Path
from collections import Counter

base = Path(__file__).resolve().parent
graph = json.loads(
    (base / "medical_knowledge_graph_enriched_preview.json").read_text(encoding="utf-8-sig")
)

nodes = {
    str(n.get("id") or n.get("cui")): n
    for n in graph["nodes"]
}

decisions = {
    ("Disruption", "CAUSES", "Security - service"):
        ("REJECT", "", "Incorrect endpoint; sentence describes public-health security, not a security service caused by disruption."),

    ("Dengue Fever", "CAUSES", "Burden"):
        ("MAP_REVERSE", "CAUSED_BY", "Disease burden due to dengue; reverse endpoints to express burden caused by dengue."),

    ("Culicidae", "FOLLOWED_BY", "Disease Outbreaks"):
        ("REJECT_ENDPOINT", "", "Evidence says mosquito reinfestations were followed by outbreaks; reinfestation is missing as the source entity."),

    ("Dengue Fever", "OCCURS_IN_REGION", "United States"):
        ("MAP", "OCCURS_IN", "Reported dengue cases in the United States; compatible with schema OCCURS_IN."),

    ("Pulse Pressure", "INDICATES", "Severe (severity modifier)"):
        ("REJECT_ENDPOINT", "", "Severe is a modifier in the sentence, not a properly linked clinical outcome entity."),

    ("public health medicine (field)", "ASSOCIATED_WITH", "World Health Organization"):
        ("REJECT_EVIDENCE", "", "Evidence concerns WHO pesticide recommendations and specifications, not a relationship between the two linked entities."),

    ("Spraying behavior", "RECOMMENDED_FOR", "Emergency Situation"):
        ("REVIEW_RELATION", "", "Evidence supports a recommendation for emergency vector control, but the relation is absent from the canonical schema."),

    ("Resistance (Psychotherapeutic)", "HAS_RISK_FACTOR", "pyrethroid resistance"):
        ("REJECT_ENDPOINT", "", "Source CUI is psychotherapeutic resistance; evidence refers to DDT resistance."),

    ("Levels (qualifier value)", "CAUSES", "Increasing (qualifier value)"):
        ("REJECT_ENDPOINT", "", "Both endpoints are generic qualifier concepts and do not represent the causal entities described."),

    ("Antibodies", "DETECTED_BY", "immunoglobulin G"):
        ("REJECT_ENDPOINT", "", "IgG is an antibody class/analyte, not the IgG ELISA test."),

    ("Chikungunya Fever", "CAUSES", "Fever"):
        ("REVIEW_KEEP", "CAUSES", "Potentially valid disease-to-symptom relationship; confirm against the complete source context."),

    ("Patients", "HAS_SYMPTOM", "Fever"):
        ("KEEP", "HAS_SYMPTOM", "Evidence explicitly describes patients presenting with fever; review Patient versus PatientGroup classification separately."),

    ("Memory B Cells", "CAUSES", "Cross Reactions"):
        ("MAP_REVERSE", "CAUSED_BY", "Cross-reactivity results from memory B cells; reverse endpoints to express the effect caused by the cells."),

    ("Isolation procedure", "FOLLOWED_BY", "Immunofluorescence assay"):
        ("REVIEW_RELATION", "", "Evidence supports a workflow sequence, but FOLLOWED_BY is absent from the canonical schema."),

    ("Base Sequence", "CAUSES", "Specific qualifier value"):
        ("REJECT_ENDPOINT", "", "Specificity is described as a property of the assay; the linked qualifier endpoints do not establish this causal edge."),

    ("Optical density units", "DETECTED_BY", "Spectrophotometers"):
        ("REVIEW_RELATION", "", "Evidence says optical density is measured by a spectrophotometer; MEASURED_BY is not in the canonical schema."),

    ("Positive", "DETECTED_BY", "Dengue Virus"):
        ("REJECT_ENDPOINT", "", "Evidence identifies IgA capture ELISA as the detection method; dengue virus is not the test endpoint."),

    ("Vascular Permeability", "CAUSES", "Hypovolemia"):
        ("MAP_REVERSE", "CAUSED_BY", "Hypovolemia due to vascular permeability; reverse endpoints to express the effect."),

    ("sentinel", "INDICATES", "Testing"):
        ("REVIEW_ENDPOINT", "", "Evidence describes sentinel surveillance and testing; the linked sentinel and testing concepts need contextual verification."),

    ("Induce (action)", "CAUSES", "Fluctuation"):
        ("REJECT_ENDPOINT", "", "Evidence says rainfall causes water-level fluctuations; rainfall is missing as the causal source."),

    ("Serologic", "CAUSES", "Dengue Fever"):
        ("REJECT_ENDPOINT", "", "Evidence says dengue is caused by serologically related viruses; Serologic is an adjective, not the causal pathogen."),

    ("Dengue Virus", "AFFECTS_BODY_SYSTEM", "Culicidae"):
        ("MAP", "TRANSMITTED_BY", "Evidence describes mosquito transmission; Culicidae is a vector taxon, not a body system."),

    ("Dengue Virus", "CAUSES", "Active immunity"):
        ("REVIEW_KEEP", "CAUSED_BY", "Infection by dengue virus leads to protective immunity; direction is reversed for CAUSED_BY, but verify whether the source should be infection rather than virus."),

    ("Epidemiology", "CAUSES", "Americas"):
        ("REJECT_EVIDENCE", "", "Evidence describes epidemiological differences in the Americas, not epidemiology causing a geographic region."),
}

rows = []
unmatched = []

for edge in graph["edges"]:
    source = nodes.get(str(edge.get("source")), {})
    target = nodes.get(str(edge.get("target")), {})
    key = (
        source.get("name", ""),
        edge.get("relation", ""),
        target.get("name", ""),
    )

    status, mapped, reason = decisions.get(
        key,
        ("UNREVIEWED", "", "No explicit decision assigned; manual review required.")
    )

    if key not in decisions:
        unmatched.append(key)

    rows.append({
        "edge_id": edge.get("id", ""),
        "source": key[0],
        "original_relation": key[1],
        "target": key[2],
        "decision": status,
        "proposed_relation": mapped,
        "reason": reason,
        "evidence_count": len(edge.get("evidence") or []),
        "evidence": " || ".join(
            str(e.get("sentence", "")) for e in (edge.get("evidence") or [])
        ),
    })

out_json = base / "medical_graph_relationship_decision_review.json"
out_csv = base / "medical_graph_relationship_decision_review.csv"

out_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

counts = Counter(r["decision"] for r in rows)

print("RELATIONSHIP DECISION REVIEW")
print("============================")
print("Unique edges:", len(rows))
for status, count in sorted(counts.items()):
    print(f"{status}: {count}")

print("\nUnmatched edges:", len(unmatched))
for item in unmatched:
    print("UNMATCHED:", item)

print("\nCSV:", out_csv.name)
print("JSON:", out_json.name)
print("Original graph and ontology were not modified.")
