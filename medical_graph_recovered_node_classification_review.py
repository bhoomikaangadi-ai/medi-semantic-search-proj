import json
import csv
from pathlib import Path

base = Path(__file__).resolve().parent
source = base / "medical_graph_umls_metadata_report.json"

report = json.loads(source.read_text(encoding="utf-8-sig"))

decisions = {
    "C1519222": ("Unclassified", "REVIEW", "Security service is not a current ontology entity class."),
    "C2828008": ("Unclassified", "REVIEW", "Burden is context-dependent and too broad for automatic classification."),
    "C0026584": ("MosquitoFamily", "NEW_CLASS_RECOMMENDED", "Culicidae is a mosquito family, not an individual species."),
    "C0012652": ("EpidemiologicalEvent", "NEW_CLASS_RECOMMENDED", "Disease outbreak is an epidemiological event."),
    "C0949236": ("ClinicalMeasurement", "NEW_CLASS_RECOMMENDED", "Pulse pressure is a physiological measurement; T040 does not establish Sign."),
    "C0034019": ("BiomedicalDiscipline", "NEW_CLASS_RECOMMENDED", "Public health medicine is a medical discipline."),
    "C0043237": ("HealthcareOrganization", "NEW_CLASS_RECOMMENDED", "World Health Organization is an organization."),
    "C0233601": ("PreventionMethod", "REVIEW", "Spraying may be preventive, but context must confirm its role."),
    "C0013956": ("EmergencyEvent", "NEW_CLASS_RECOMMENDED", "Emergency situation is an event or situation, not a medical complication by default."),
    "C0237834": ("Unclassified", "REJECT_MAPPING_REVIEW_CUI", "Psychotherapeutic resistance may be an incorrect concept for the intended mention."),
    "C1326927": ("ResistanceFactor", "REVIEW_OBSOLETE_UMLS", "UMLS concept is marked obsolete; verify a replacement concept before use."),
    "C0441889": ("Unclassified", "EXCLUDE_GENERIC_QUALIFIER", "Generic qualifier value is not a useful medical graph entity."),
    "C0030705": ("Patient", "NEW_CLASS_RECOMMENDED", "T101 identifies patients, not the existing PatientGroup class T100."),
    "C0682638": ("Cell", "NEW_CLASS_RECOMMENDED", "T025 supports a cell classification; not BodySystem."),
    "C0010357": ("ImmunologicReaction", "NEW_CLASS_RECOMMENDED", "Cross-reaction is an immunological reaction; not a Sign by T044."),
    "C0004793": ("MolecularSequence", "NEW_CLASS_RECOMMENDED", "Base sequence is a molecular sequence concept."),
    "C0205369": ("Unclassified", "EXCLUDE_GENERIC_QUALIFIER", "Generic qualifier value is not a useful medical graph entity."),
    "C0439164": ("MeasurementUnit", "NEW_CLASS_RECOMMENDED", "Optical density units describe a measurement unit."),
    "C0183400": ("DiagnosticInstrument", "NEW_CLASS_RECOMMENDED", "Spectrophotometer is an instrument, not a DiagnosticTest."),
    "C0162337": ("PhysiologicalProcess", "REVIEW", "Vascular permeability needs contextual confirmation and a suitable class."),
    "C0546884": ("Sign", "EXISTING_CLASS_SUPPORTED", "UMLS semantic type T033 matches the schema Sign class."),
    "C0950580": ("Unclassified", "REVIEW_AMBIGUOUS_CUI", "Multiple semantic types T109 and T131; sentinel is ambiguous."),
    "C0020965": ("PhysiologicalProcess", "REVIEW_NEW_CLASS", "Active immunity is an immunological physiological concept, not BodySystem."),
    "C0014507": ("BiomedicalDiscipline", "NEW_CLASS_RECOMMENDED", "Epidemiology is a biomedical discipline."),
}

rows = []

for item in report["results"]:
    cui = item["cui"]
    suggested, status, reason = decisions.get(
        cui, ("Unclassified", "REVIEW", "No automatic decision available.")
    )
    rows.append({
        "cui": cui,
        "graph_name": item["graph_name"],
        "umls_canonical_name": item["umls_canonical_name"],
        "umls_semantic_types": ";".join(item["umls_semantic_types"]),
        "suggested_project_class": suggested,
        "decision_status": status,
        "reason": reason,
        "umls_definition": item["umls_definition"],
    })

out_json = base / "medical_graph_recovered_node_classification_review.json"
out_csv = base / "medical_graph_recovered_node_classification_review.csv"

out_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

from collections import Counter
counts = Counter(row["decision_status"] for row in rows)

print("CLASSIFICATION REVIEW CREATED")
print("==============================")
print("Nodes reviewed:", len(rows))
for status, count in sorted(counts.items()):
    print(f"{status}: {count}")
print("CSV:", out_csv.name)
print("JSON:", out_json.name)
print("\nOriginal graph and ontology were not modified.")
