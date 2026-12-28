
import json
from pathlib import Path
from urllib.parse import quote

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, RDFS, XSD


ROOT = Path(__file__).resolve().parent.parent
GRAPH_FILE = ROOT / "medical_knowledge_graph.json"

MED = Namespace("http://medicalgraphrag.org/ontology/")


class MedicalSPARQLReasoner:
    def __init__(self, graph_file=GRAPH_FILE):
        self.graph = Graph()
        self.graph.bind("med", MED)
        self.graph.bind("rdfs", RDFS)

        with open(graph_file, "r", encoding="utf-8") as file:
            data = json.load(file)

        self._load_nodes(data.get("nodes", []))
        self._load_edges(data.get("edges", []))

    def _entity_uri(self, entity_id):
        safe_id = quote(str(entity_id), safe="")
        return MED[f"entity/{safe_id}"]

    def _load_nodes(self, nodes):
        for node in nodes:
            entity_id = node.get("id") or node.get("cui")

            if not entity_id:
                continue

            entity_uri = self._entity_uri(entity_id)

            self.graph.add((entity_uri, RDF.type, MED.MedicalEntity))

            name = node.get("name") or node.get("canonical_name")
            if name:
                self.graph.add(
                    (entity_uri, RDFS.label, Literal(name))
                )

            ontology_class = node.get("ontology_class")
            if ontology_class:
                self.graph.add(
                    (
                        entity_uri,
                        MED.ontologyClass,
                        Literal(ontology_class),
                    )
                )

            for semantic_type in node.get("semantic_types", []):
                self.graph.add(
                    (
                        entity_uri,
                        MED.semanticType,
                        Literal(semantic_type),
                    )
                )

            for mention in node.get("mentions", []):
                self.graph.add(
                    (
                        entity_uri,
                        MED.alternativeLabel,
                        Literal(mention),
                    )
                )

            for chunk_id in node.get("chunk_ids", []):
                self.graph.add(
                    (
                        entity_uri,
                        MED.sourceChunk,
                        Literal(str(chunk_id)),
                    )
                )

    def _load_edges(self, edges):
        for index, edge in enumerate(edges):
            source_id = edge.get("source")
            target_id = edge.get("target")
            relation = edge.get("relation")

            if not source_id or not target_id or not relation:
                continue

            source_uri = self._entity_uri(source_id)
            target_uri = self._entity_uri(target_id)

            relation_name = str(relation).strip().upper()
            relation_uri = MED[quote(relation_name, safe="_")]

            # Add the direct relationship triple.
            self.graph.add(
                (source_uri, relation_uri, target_uri)
            )

            # Preserve relationship confidence.
            confidence = edge.get("confidence")
            if confidence is not None:
                self.graph.add(
                    (
                        source_uri,
                        MED.relationshipConfidence,
                        Literal(float(confidence), datatype=XSD.float),
                    )
                )

            # Preserve evidence associated with this relationship.
            for evidence_index, evidence in enumerate(
                edge.get("evidence", [])
            ):
                evidence_uri = MED[
                    f"evidence/{index}/{evidence_index}"
                ]

                self.graph.add(
                    (evidence_uri, RDF.type, MED.RelationshipEvidence)
                )
                self.graph.add(
                    (evidence_uri, MED.evidenceFor, source_uri)
                )
                self.graph.add(
                    (evidence_uri, MED.evidenceTarget, target_uri)
                )
                self.graph.add(
                    (
                        evidence_uri,
                        MED.evidenceRelation,
                        Literal(relation_name),
                    )
                )

                for field in (
                    "chunk_id",
                    "sentence",
                    "phrase",
                    "source_path",
                ):
                    value = evidence.get(field)

                    if value is not None:
                        self.graph.add(
                            (
                                evidence_uri,
                                MED[field],
                                Literal(str(value)),
                            )
                        )

    
    def find_relationships(self, entity_name):
        query = """
        PREFIX med: <http://medicalgraphrag.org/ontology/>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

            SELECT DISTINCT
            ?entity
            ?entityName
            ?relation
            ?relatedEntity
            ?relatedName
            ?evidenceSentence
            ?evidencePhrase
            ?evidenceChunk
            ?evidenceDocument
        WHERE {
            ?entity a med:MedicalEntity ;
                    rdfs:label ?entityName .

            FILTER(CONTAINS(
                LCASE(STR(?entityName)),
                LCASE(?searchName)
            ))

            ?entity ?relation ?relatedEntity .

            ?relatedEntity a med:MedicalEntity ;
                           rdfs:label ?relatedName .

            FILTER(
                STRSTARTS(
                    STR(?relation),
                    "http://medicalgraphrag.org/ontology/"
                )
            )

            BIND(
                REPLACE(
                    STR(?relation),
                    "^http://medicalgraphrag.org/ontology/",
                    ""
                )
                AS ?relationName
            )

            ?evidence a med:RelationshipEvidence ;
                      med:evidenceFor ?entity ;
                      med:evidenceTarget ?relatedEntity ;
                      med:evidenceRelation ?evidenceRelation .

            FILTER(
                STR(?evidenceRelation) = ?relationName
            )

            OPTIONAL {
                ?evidence med:sentence ?evidenceSentence .
            }

            OPTIONAL {
                ?evidence med:phrase ?evidencePhrase .
            }

            OPTIONAL {
                ?evidence med:chunk_id ?evidenceChunk .
            }

            OPTIONAL {
                ?evidence med:source_path ?evidenceDocument .
            }
        }
        LIMIT 50
        """

        results = self.graph.query(
            query,
            initBindings={
                "searchName": Literal(entity_name)
            },
        )

        relationships = []

        for row in results:
            relationships.append(
                {
                    "entity": str(row.entityName),
                    "relation": str(row.relation).rsplit("/", 1)[-1],
                    "entity_id": str(row.entity),
                    "relation_id": str(row.relation),
                    "related_entity": str(row.relatedEntity),
                    "related_name": str(row.relatedName),
                    "evidence_sentence": (
                        str(row.evidenceSentence)
                        if row.evidenceSentence is not None
                        else ""
                    ),
                    "evidence_phrase": (
                        str(row.evidencePhrase)
                        if row.evidencePhrase is not None
                        else ""
                    ),
                    "evidence_chunk_id": (
                        str(row.evidenceChunk)
                        if row.evidenceChunk is not None
                        else ""
                    ),
                    "evidence_document": (
                        str(row.evidenceDocument)
                        if row.evidenceDocument is not None
                        else ""
                    ),
                }
            )

        return relationships


    def get_graph_stats(self):
         medical_entities = set(
            self.graph.subjects(
                RDF.type,
                MED.MedicalEntity,
            )
        )

         unique_relationships = set()

         for source, relation, target in self.graph:
            if (
                source in medical_entities
                and target in medical_entities
                and isinstance(relation, URIRef)
                and str(relation).startswith(str(MED))
            ):
                unique_relationships.add(
                    (source, relation, target)
                )

         evidence_records = set(
            self.graph.subjects(
                RDF.type,
                MED.RelationshipEvidence,
            )
        )

         return {
            "triples": len(self.graph),
            "entities": len(medical_entities),
            "unique_relationships": len(unique_relationships),
            "evidence_records": len(evidence_records),
    }