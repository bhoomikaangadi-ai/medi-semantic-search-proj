
# ============================================================
# NEO4J MEDICAL GRAPH RETRIEVER
# Evidence-driven Medical Graph RAG retrieval
#
# Existing graph schema is preserved.
# No graph rebuilding or importing is performed.
#
# Retrieval sources:
#   1. Lexical document-chunk retrieval
#   2. Ontology concept matching
#   3. Chunk-to-ontology associations
#   4. Medical entity retrieval
#   5. Evidence ranking and intent classification
#
# IMPORTANT:
# Retrieval scores are heuristic relevance scores.
# TEXT_MATCHED means a phrase occurs in the chunk.
# It does NOT independently validate a clinical claim.
# ============================================================

import os
import re
import json

from typing import (
    Any,
    Dict,
    List,
    Optional,
    Set,
    Tuple
)

from neo4j import GraphDatabase


# ============================================================
# NEO4J CONFIGURATION
# ============================================================

NEO4J_URI = os.getenv(
    "NEO4J_URI",
    "bolt://127.0.0.1:7687"
)

NEO4J_USERNAME = os.getenv(
    "NEO4J_USERNAME",
    "neo4j"
)

NEO4J_PASSWORD = os.getenv(
    "NEO4J_PASSWORD"
)

NEO4J_DATABASE = os.getenv(
    "NEO4J_DATABASE",
    "neo4j"
)


# ============================================================
# RETRIEVAL CONFIGURATION
# ============================================================

MAX_EVIDENCE_CHUNKS = 120

DEFAULT_LIMIT = 10

ONTOLOGY_LIMIT = 100

LOAD_ALL_ONTOLOGY_CONCEPTS = True

MIN_EVIDENCE_SCORE = 0.0

MAX_ASSOCIATIONS_PER_CHUNK = 100


# ============================================================
# GENERIC CONCEPT FILTER
# ============================================================

GENERIC_CONCEPTS = {
    "increase",
    "increasing",
    "decrease",
    "decreasing",
    "reduced",
    "reduction",
    "improved",
    "improvement",
    "severe",
    "severity",
    "positive",
    "negative",
    "abnormality",
    "accumulation",
    "leakage",
    "detection",
    "manifest",
    "organized",
    "adult",
    "child",
    "patient",
    "treating",
    "analysis",
    "condition",
    "finding",
    "procedure",
    "sign",
    "symptom",
    "management",
    "disease",
    "clinical",
    "medical",
    "diagnosis",
    "treatment",
    "test",
    "examination",
    "result"
}


GENERIC_QUERY_TERMS = {
    "management",
    "manage",
    "treatment",
    "treat",
    "symptom",
    "symptoms",
    "sign",
    "signs",
    "warning",
    "clinical",
    "condition",
    "disease",
    "medical",
    "patient",
    "patients",
    "diagnosis",
    "diagnostic",
    "investigation",
    "investigations",
    "laboratory",
    "test",
    "tests",
    "complication",
    "complications",
    "prevention",
    "prevent",
    "monitoring",
    "monitor"
}


# ============================================================
# CLINICAL INDICATORS
# ============================================================

WARNING_INDICATORS = [
    "warning signs",
    "warning sign",
    "abdominal pain",
    "abdominal tenderness",
    "persistent vomiting",
    "clinical fluid accumulation",
    "fluid accumulation",
    "mucosal bleeding",
    "mucosal bleed",
    "lethargy",
    "restlessness",
    "liver enlargement",
    "hepatomegaly",
    "rising haematocrit",
    "rising hematocrit",
    "increasing haematocrit",
    "increasing hematocrit",
    "falling platelet count",
    "decreasing platelet count",
    "rapid decrease in platelet count",
    "plasma leakage",
    "respiratory distress",
    "shock",
    "severe bleeding",
    "severe haemorrhage",
    "severe hemorrhage",
    "organ impairment"
]


SEVERE_DENGUE_INDICATORS = [
    "severe dengue",
    "severe plasma leakage",
    "dengue shock",
    "shock",
    "respiratory distress",
    "severe bleeding",
    "severe haemorrhage",
    "severe hemorrhage",
    "severe organ impairment",
    "hepatic damage",
    "acute kidney injury",
    "organ failure"
]


MANAGEMENT_INDICATORS = [
    "management",
    "clinical management",
    "treatment",
    "treated with",
    "fluid replacement",
    "fluid resuscitation",
    "fluid therapy",
    "intravenous",
    "iv fluid",
    "isotonic crystalloid",
    "crystalloid solutions",
    "ringer",
    "normal saline",
    "blood transfusion",
    "transfusion",
    "monitoring",
    "monitor vital signs",
    "urine output",
    "fluid balance",
    "reassess",
    "reassessment",
    "refer for admission",
    "emergency treatment",
    "supportive care",
    "oral rehydration",
    "oral fluids",
    "oxygen therapy"
]


LABORATORY_INDICATORS = [
    "full blood count",
    "complete blood count",
    "blood count",
    "haematocrit",
    "hematocrit",
    "platelet count",
    "white blood cell",
    "white cell count",
    "wbc",
    "blood glucose",
    "glucose level",
    "renal function",
    "liver function",
    "liver enzymes",
    "aspartate aminotransferase",
    "alanine aminotransferase",
    "ast",
    "alt",
    "coagulation profile",
    "coagulation tests",
    "prothrombin time",
    "activated partial thromboplastin time",
    "aptt",
    "organ function tests",
    "laboratory tests",
    "laboratory investigations",
    "serum creatinine",
    "blood urea",
    "electrolytes",
    "serum electrolytes",
    "urinalysis",
    "blood culture",
    "serological test",
    "serology",
    "pcr",
    "polymerase chain reaction",
    "antigen test",
    "ns1 antigen",
    "dengue igm",
    "dengue igg"
]


MONITORING_INDICATORS = [
    "monitor",
    "monitoring",
    "vital signs",
    "peripheral perfusion",
    "urine output",
    "fluid intake",
    "fluid losses",
    "haematocrit",
    "hematocrit",
    "blood glucose",
    "fluid balance",
    "repeat hct",
    "reassess",
    "capillary refill",
    "blood pressure",
    "pulse pressure",
    "heart rate",
    "respiratory rate",
    "oxygen saturation"
]


PREVENTION_INDICATORS = [
    "prevention",
    "prevent",
    "preventive measures",
    "vector control",
    "mosquito control",
    "mosquito bite",
    "insecticide",
    "insecticide-treated",
    "eliminate breeding sites",
    "remove stagnant water",
    "vaccination",
    "vaccine",
    "protective clothing",
    "insect repellent",
    "bed nets"
]


DIAGNOSIS_INDICATORS = [
    "diagnosis",
    "diagnostic criteria",
    "diagnostic test",
    "laboratory confirmation",
    "clinical diagnosis",
    "serological test",
    "serology",
    "pcr",
    "polymerase chain reaction",
    "antigen detection",
    "ns1 antigen",
    "igm antibody",
    "igg antibody",
    "blood test",
    "differential diagnosis"
]


SYMPTOM_INDICATORS = [
    "fever",
    "headache",
    "muscle pain",
    "joint pain",
    "myalgia",
    "arthralgia",
    "rash",
    "nausea",
    "vomiting",
    "abdominal pain",
    "fatigue",
    "weakness",
    "bleeding",
    "cough",
    "breathlessness",
    "shortness of breath",
    "diarrhoea",
    "diarrhea",
    "chest pain",
    "swelling",
    "loss of appetite"
]


# ============================================================
# ONTOLOGY CATEGORY MAPPING
# ============================================================

INTENT_CATEGORIES = {

    "symptom": {
        "Symptom",
        "Sign"
    },

    "management": {
        "Treatment",
        "Medication",
        "PreventionMethod"
    },

    "laboratory": {
        "LaboratoryTest",
        "DiagnosticTest"
    },

    "diagnosis": {
        "LaboratoryTest",
        "DiagnosticTest",
        "Disease"
    },

    "condition": {
        "Disease",
        "Complication"
    },

    "prevention": {
        "PreventionMethod",
        "Medication"
    },

    "geographic": {
        "GeographicRegion",
        "MosquitoSpecies"
    }
}


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(value: Any) -> str:

    if value is None:
        return ""

    text = str(value).lower()

    text = text.replace("â€™", "'")
    text = text.replace("â€“", "-")
    text = text.replace("â€”", "-")

    text = re.sub(
        r"[^a-z0-9\s\-']",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def phrase_in_text(
    phrase: str,
    text: str
) -> bool:

    phrase = normalize_text(phrase)
    text = normalize_text(text)

    if not phrase or not text:
        return False

    pattern = (
        r"(?<![a-z0-9])"
        + re.escape(phrase)
        + r"(?![a-z0-9])"
    )

    return bool(
        re.search(pattern, text)
    )


def find_matching_phrases(
    text: str,
    indicators: List[str]
) -> List[str]:

    normalized = normalize_text(text)

    return [
        indicator
        for indicator in indicators
        if phrase_in_text(indicator, normalized)
    ]


def safe_json(value: Any) -> Any:

    if not isinstance(value, str):
        return value

    try:
        return json.loads(value)

    except (ValueError, TypeError):
        return value


def ensure_list(value: Any) -> List[Any]:

    value = safe_json(value)

    if value is None:
        return []

    if isinstance(value, list):
        return value

    if isinstance(value, tuple):
        return list(value)

    if isinstance(value, set):
        return list(value)

    return [value]


def unique_strings(values: List[Any]) -> List[str]:

    results = []
    seen = set()

    for value in values:

        if value is None:
            continue

        value = str(value).strip()

        if not value:
            continue

        key = normalize_text(value)

        if key in seen:
            continue

        seen.add(key)
        results.append(value)

    return results


# ============================================================
# NEO4J MEDICAL GRAPH RETRIEVER
# ============================================================

class Neo4jMedicalRetriever:

    # ========================================================
    # INITIALIZATION
    # ========================================================

    def __init__(self) -> None:

        if not NEO4J_PASSWORD:

            raise ValueError(
                "NEO4J_PASSWORD is not configured. "
                "Set it in your PowerShell environment."
            )

        self.driver = GraphDatabase.driver(
            NEO4J_URI,
            auth=(
                NEO4J_USERNAME,
                NEO4J_PASSWORD
            )
        )

        self.driver.verify_connectivity()

        print("Neo4j connection successful.")
        print(f"Database: {NEO4J_DATABASE}")

    # ========================================================
    # CLOSE CONNECTION
    # ========================================================

    def close(self) -> None:

        if getattr(self, "driver", None):
            self.driver.close()

    # ========================================================
    # EXECUTE READ QUERY
    # ========================================================

    def _execute(
        self,
        query: str,
        parameters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:

        parameters = parameters or {}

        with self.driver.session(
            database=NEO4J_DATABASE
        ) as session:

            result = session.execute_read(
                lambda tx: list(
                    tx.run(
                        query,
                        **parameters
                    )
                )
            )

            return [
                record.data()
                for record in result
            ]

    # ========================================================
    # QUERY TERM EXTRACTION
    # ========================================================

    @staticmethod
    def _extract_terms(
        query: str
    ) -> List[str]:

        terms = re.findall(
            r"[a-zA-Z0-9]+",
            query.lower()
        )

        stopwords = {
            "what", "which", "when", "where",
            "does", "do", "did", "the", "and",
            "for", "with", "from", "this", "that",
            "are", "is", "was", "were", "how",
            "can", "could", "should", "would",
            "tell", "me", "about", "explain",
            "give", "find", "show", "patient",
            "please", "of", "in", "on", "to",
            "a", "an", "their", "its", "what's",
            "who", "whom", "why", "has", "have",
            "had", "be", "been", "being",
            "there", "these", "those", "it",
            "than", "then", "also"
        }

        return list(dict.fromkeys(
            term
            for term in terms
            if term not in stopwords
            and len(term) > 1
        ))

    # ========================================================
    # QUERY INTENT DETECTION
    # ========================================================

    @staticmethod
    def _detect_query_intents(
        query: str
    ) -> Set[str]:

        text = normalize_text(query)

        intents = set()

        if any(
            phrase in text
            for phrase in [
                "symptom",
                "symptoms",
                "warning sign",
                "warning signs",
                "clinical feature",
                "clinical features",
                "manifestation",
                "manifestations",
                "signs",
                "sign and symptom"
            ]
        ):
            intents.add("symptom")

        if any(
            phrase in text
            for phrase in [
                "management",
                "treatment",
                "treat",
                "therapy",
                "fluid replacement",
                "fluid resuscitation",
                "manage",
                "how to treat",
                "how is it treated"
            ]
        ):
            intents.add("management")

        if any(
            phrase in text
            for phrase in [
                "laboratory",
                "laboratory test",
                "blood test",
                "investigation",
                "investigations",
                "haematocrit",
                "hematocrit",
                "platelet",
                "diagnostic test",
                "lab test",
                "lab investigation"
            ]
        ):
            intents.add("laboratory")

        if any(
            phrase in text
            for phrase in [
                "diagnosis",
                "diagnose",
                "diagnosed",
                "diagnostic",
                "confirm the disease",
                "confirm infection",
                "how to identify",
                "how is it detected"
            ]
        ):
            intents.add("diagnosis")

        if any(
            phrase in text
            for phrase in [
                "condition",
                "disease",
                "complication",
                "complications",
                "consequence",
                "outcome"
            ]
        ):
            intents.add("condition")

        if any(
            phrase in text
            for phrase in [
                "prevention",
                "prevent",
                "preventive",
                "prophylaxis",
                "avoid infection",
                "reduce transmission"
            ]
        ):
            intents.add("prevention")

        if any(
            phrase in text
            for phrase in [
                "geographic",
                "region",
                "mosquito species",
                "vector species",
                "distribution"
            ]
        ):
            intents.add("geographic")

        return intents

    # ========================================================
    # LOAD ONTOLOGY CONCEPTS
    # ========================================================

    def _load_ontology_concepts(
        self,
        limit: int = ONTOLOGY_LIMIT
    ) -> List[Dict[str, Any]]:

        if LOAD_ALL_ONTOLOGY_CONCEPTS:

            cypher = """
            MATCH (o:OntologyConcept)

            RETURN
                o.canonical_name AS canonical_name,
                o.cui AS cui,
                o.ontology_class AS ontology_class,
                o.semantic_types AS semantic_types,
                o.mentions AS mentions,
                o.chunk_ids AS chunk_ids,
                o.best_score AS best_score,
                o.raw_json AS raw_json

            ORDER BY o.best_score DESC
            """

            return self._execute(cypher)

        cypher = """
        MATCH (o:OntologyConcept)

        RETURN
            o.canonical_name AS canonical_name,
            o.cui AS cui,
            o.ontology_class AS ontology_class,
            o.semantic_types AS semantic_types,
            o.mentions AS mentions,
            o.chunk_ids AS chunk_ids,
            o.best_score AS best_score,
            o.raw_json AS raw_json

        ORDER BY o.best_score DESC

        LIMIT $limit
        """

        return self._execute(
            cypher,
            {"limit": limit}
        )

    # ========================================================
    # SCORE ONTOLOGY CONCEPT
    # ========================================================

    def _score_ontology_concept(
        self,
        query: str,
        terms: List[str],
        concept: Dict[str, Any]
    ) -> Dict[str, Any]:

        canonical = (
            concept.get("canonical_name")
            or ""
        )

        mentions = ensure_list(
            concept.get("mentions")
        )

        query_normalized = normalize_text(query)

        canonical_normalized = normalize_text(
            canonical
        )

        matched_terms = []
        matched_mentions = []

        canonical_match = False

        if (
            canonical_normalized
            and phrase_in_text(
                canonical_normalized,
                query_normalized
            )
        ):
            canonical_match = True

        for term in terms:

            if phrase_in_text(
                term,
                canonical_normalized
            ):
                matched_terms.append(term)

        for mention in mentions:

            if phrase_in_text(
                str(mention),
                query_normalized
            ):
                matched_mentions.append(
                    str(mention)
                )

        score = 0.0

        if canonical_match:
            score += 15.0

        score += len(matched_terms) * 2.0
        score += len(matched_mentions) * 3.0

        category = (
            concept.get("ontology_class")
            or "Unknown"
        )

        generic = (
            normalize_text(canonical)
            in GENERIC_CONCEPTS
        )

        if generic:
            score -= 8.0

        if (
            not canonical_match
            and len(matched_terms) == 1
            and len(canonical_normalized.split()) > 1
        ):
            score -= 1.0

        return {
            **concept,
            "mentions": mentions,
            "chunk_ids": ensure_list(
                concept.get("chunk_ids")
            ),
            "matched_terms": matched_terms,
            "matched_mentions": matched_mentions,
            "canonical_name_found": canonical_match,
            "is_generic_concept": generic,
            "relevance_score": round(
                max(score, 0.0),
                3
            ),
            "ontology_class": category
        }

    # ========================================================
    # FIND ONTOLOGY MATCHES
    # ========================================================

    def _find_ontology_matches(
        self,
        query: str,
        limit: int = 30
    ) -> List[Dict[str, Any]]:

        terms = self._extract_terms(query)

        if not terms:
            return []

        concepts = self._load_ontology_concepts(
            limit=ONTOLOGY_LIMIT
        )

        results = []

        for concept in concepts:

            scored = self._score_ontology_concept(
                query,
                terms,
                concept
            )

            if scored["relevance_score"] <= 0:
                continue

            results.append(scored)

        results.sort(
            key=lambda item: (
                item["relevance_score"],
                item["canonical_name_found"],
                len(item["matched_mentions"])
            ),
            reverse=True
        )

        return results[:limit]

    # ========================================================
    # SEARCH MEDICAL ENTITIES
    # ========================================================

    def search_medical_entities(
        self,
        query: str,
        limit: int = 10
    ) -> List[Dict[str, Any]]:

        terms = self._extract_terms(query)

        useful_terms = [
            term
            for term in terms
            if term not in GENERIC_QUERY_TERMS
        ]

        if not useful_terms:
            return []

        cypher = """
        MATCH (c:MedicalGraphEntity)

        WHERE c.node_type = 'MedicalConcept'

        WITH c,

             [
                term IN $terms
                WHERE
                    toLower(coalesce(c.name, ''))
                        CONTAINS term

                    OR

                    toLower(
                        coalesce(c.canonical_name, '')
                    ) CONTAINS term
             ] AS matched_terms

        WHERE size(matched_terms) > 0

        RETURN
            c.name AS name,
            c.id AS id,
            c.node_type AS node_type,
            c.semantic_type AS semantic_type,
            c.raw_json AS raw_json,
            matched_terms,
            size(matched_terms) AS relevance_score

        ORDER BY relevance_score DESC, name ASC

        LIMIT $candidate_limit
        """

        rows = self._execute(
            cypher,
            {
                "terms": useful_terms,
                "candidate_limit": max(limit * 5, 30)
            }
        )

        results = []

        for item in rows:

            name = item.get("name") or ""

            normalized_name = normalize_text(name)

            if normalized_name in GENERIC_CONCEPTS:
                continue

            meaningful_matches = [
                term
                for term in (
                    item.get("matched_terms") or []
                )
                if term not in GENERIC_QUERY_TERMS
            ]

            if not meaningful_matches:
                continue

            item["matched_terms"] = meaningful_matches

            item["relevance_score"] = (
                len(meaningful_matches)
            )

            results.append(item)

        results.sort(
            key=lambda item: (
                item["relevance_score"],
                len(
                    normalize_text(
                        item.get("name")
                    ).split()
                )
            ),
            reverse=True
        )

        return results[:limit]

    # ========================================================
    # FETCH LEXICAL DOCUMENT CHUNKS
    # ========================================================

    def _fetch_lexical_chunks(
        self,
        query: str,
        terms: List[str],
        limit: int = MAX_EVIDENCE_CHUNKS
    ) -> List[Dict[str, Any]]:

        if not terms:
            return []

        cypher = """
        MATCH (d:MedicalGraphEntity)

        WHERE d.node_type = 'DocumentChunk'

        WITH d,
             toLower(coalesce(d.text, '')) AS chunk_text

        WITH d,
             [
                term IN $terms
                WHERE chunk_text CONTAINS term
             ] AS matched_terms

        WHERE size(matched_terms) > 0

        OPTIONAL MATCH
            (d)-[r:MENTIONS]->(c:MedicalGraphEntity)

        WHERE c.node_type = 'MedicalConcept'

        WITH d,
             matched_terms,
             collect(
                CASE
                    WHEN c IS NOT NULL THEN {
                        concept: c.name,
                        concept_id: c.id,
                        mention_text: r.mention_text,
                        mention_score: r.score
                    }
                    ELSE null
                END
             ) AS raw_concepts

        RETURN
            d.name AS chunk_name,
            d.id AS chunk_id,
            d.chunk_id AS alternate_chunk_id,
            d.text AS text,
            d.document AS document,
            d.document_path AS document_path,
            d.source AS source,
            matched_terms,

            [
                x IN raw_concepts
                WHERE x IS NOT NULL
            ] AS matched_concepts

        ORDER BY size(matched_terms) DESC

        LIMIT $limit
        """

        return self._execute(
            cypher,
            {
                "terms": terms,
                "limit": limit
            }
        )

    # ========================================================
    # FETCH CHUNKS ASSOCIATED WITH ONTOLOGY CONCEPTS
    # ========================================================

    def _fetch_ontology_chunks(
        self,
        concepts: List[Dict[str, Any]],
        limit: int = MAX_EVIDENCE_CHUNKS
    ) -> List[Dict[str, Any]]:

        chunk_ids = set()

        for concept in concepts:

            for chunk_id in ensure_list(
                concept.get("chunk_ids")
            ):

                if chunk_id is not None:
                    chunk_ids.add(str(chunk_id))

        if not chunk_ids:
            return []

        cypher = """
        MATCH (d:MedicalGraphEntity)

        WHERE d.node_type = 'DocumentChunk'

          AND (
              toString(d.id) IN $chunk_ids

              OR

              toString(d.chunk_id) IN $chunk_ids
          )

        RETURN
            d.name AS chunk_name,
            d.id AS chunk_id,
            d.chunk_id AS alternate_chunk_id,
            d.text AS text,
            d.document AS document,
            d.document_path AS document_path,
            d.source AS source,
            [] AS matched_terms,
            [] AS matched_concepts

        LIMIT $limit
        """

        return self._execute(
            cypher,
            {
                "chunk_ids": list(chunk_ids),
                "limit": limit
            }
        )

    # ========================================================
    # BATCH CHUNK ONTOLOGY ASSOCIATIONS
    # ========================================================

    def _fetch_chunk_associations_batch(
        self,
        chunks: List[Dict[str, Any]]
    ) -> Dict[str, List[Dict[str, Any]]]:

        chunk_ids = set()

        for chunk in chunks:

            for key in [
                "chunk_id",
                "alternate_chunk_id"
            ]:

                value = chunk.get(key)

                if value is not None:
                    chunk_ids.add(str(value))

        if not chunk_ids:
            return {}

        cypher = """
        MATCH (o:OntologyConcept)

        UNWIND coalesce(o.chunk_ids, []) AS linked_id

        WITH
            o,
            toString(linked_id) AS linked_id

        WHERE linked_id IN $chunk_ids

        RETURN
            linked_id AS chunk_id,
            o.canonical_name AS canonical_name,
            o.cui AS cui,
            o.ontology_class AS ontology_class,
            o.semantic_types AS semantic_types,
            o.mentions AS mentions,
            o.best_score AS best_score

        ORDER BY best_score DESC
        """

        rows = self._execute(
            cypher,
            {
                "chunk_ids": list(chunk_ids)
            }
        )

        associations = {}

        for row in rows:

            chunk_id = str(
                row.get("chunk_id")
            )

            associations.setdefault(
                chunk_id,
                []
            )

            associations[chunk_id].append({

                "canonical_name": row.get(
                    "canonical_name"
                ),

                "cui": row.get("cui"),

                "ontology_class": row.get(
                    "ontology_class"
                ),

                "semantic_types": ensure_list(
                    row.get("semantic_types")
                ),

                "mentions": ensure_list(
                    row.get("mentions")
                ),

                "best_score": row.get(
                    "best_score"
                ),

                "chunk_id": chunk_id,

                "association_type": "CHUNK_LINKED",

                "text_matched": False
            })

        for chunk_id in associations:

            associations[chunk_id] = (
                associations[chunk_id][
                    :MAX_ASSOCIATIONS_PER_CHUNK
                ]
            )

        return associations

    # ========================================================
    # GET CHUNK ONTOLOGY ASSOCIATIONS
    # ========================================================

    def _concept_chunk_associations(
        self,
        chunk: Dict[str, Any],
        association_map: Optional[
            Dict[str, List[Dict[str, Any]]]
        ] = None
    ) -> List[Dict[str, Any]]:

        if association_map is None:

            association_map = (
                self._fetch_chunk_associations_batch(
                    [chunk]
                )
            )

        results = []

        for key in [
            "chunk_id",
            "alternate_chunk_id"
        ]:

            chunk_id = chunk.get(key)

            if chunk_id is None:
                continue

            results.extend(
                association_map.get(
                    str(chunk_id),
                    []
                )
            )

        unique = {}

        for item in results:

            key = (
                item.get("cui"),
                normalize_text(
                    item.get("canonical_name")
                )
            )

            unique[key] = item

        return list(unique.values())

    # ========================================================
    # INTENT CATEGORY MATCHING
    # ========================================================

    def _get_relevant_categories(
        self,
        intents: Set[str],
        allowed_classes: Optional[List[str]] = None
    ) -> Set[str]:

        categories = set()

        for intent in intents:

            categories.update(
                INTENT_CATEGORIES.get(
                    intent,
                    set()
                )
            )

        if allowed_classes:
            categories.update(allowed_classes)

        return categories

    # ========================================================
    # SCORE DOCUMENT CHUNK
    # ========================================================

    
    # ========================================================
    # SCORE DOCUMENT EVIDENCE
    # ========================================================

    def _score_document_chunk(
        self,
        query: str,
        terms: List[str],
        chunk: Dict[str, Any],
        associations: List[Dict[str, Any]],
        allowed_classes: Optional[List[str]] = None
    ) -> Dict[str, Any]:

        text = chunk.get("text") or ""
        normalized_text = normalize_text(text)
        query_normalized = normalize_text(query)

        intents = self._detect_query_intents(query)

        relevant_categories = self._get_relevant_categories(
            intents,
            allowed_classes
        )

        # ----------------------------------------------------
        # HELPERS
        # ----------------------------------------------------

        def unique(items):
            return list(dict.fromkeys(items))

        def matches(phrases):
            return find_matching_phrases(
                normalized_text,
                unique(phrases)
            )

        def capped_count(items, maximum=6):
            return min(len(items), maximum)

        matched_terms = [
            term for term in terms
            if term and phrase_in_text(
                term,
                normalized_text
            )
        ]

        # ----------------------------------------------------
        # CLINICAL INDICATORS
        # ----------------------------------------------------

        warning_matches = matches(WARNING_INDICATORS)
        severe_matches = matches(SEVERE_DENGUE_INDICATORS)
        management_matches = matches(MANAGEMENT_INDICATORS)
        laboratory_matches = matches(LABORATORY_INDICATORS)
        monitoring_matches = matches(MONITORING_INDICATORS)
        symptom_matches = matches(SYMPTOM_INDICATORS)

        # ----------------------------------------------------
        # DIAGNOSIS INDICATORS
        # ----------------------------------------------------

        diagnosis_specific = [
            "presumptive diagnosis",
            "probable dengue",
            "laboratory confirmed dengue",
            "laboratory-confirmed dengue",
            "diagnostic criteria",
            "criteria for dengue",
            "criteria for severe dengue",
            "dengue classification",
            "clinical classification",
            "case classification",
            "differential diagnosis",
            "diagnosis of dengue",
            "diagnostic evaluation",
            "severe plasma leakage",
            "severe organ impairment",
            "severe bleeding",
            "severe haemorrhage",
            "severe hemorrhage",
            "shock due to plasma leakage",
            "fluid accumulation with respiratory distress",
            "altered level of consciousness",
            "acute renal failure",
            "acute liver failure",
            "coagulopathy",
            "progressive increase in haematocrit",
            "rapid decrease in platelet count",
            "ast or alt",
            "impaired consciousness"
        ]

        diagnosis_matches = matches(
            DIAGNOSIS_INDICATORS + diagnosis_specific
        )

        # ----------------------------------------------------
        # PREVENTION INDICATORS
        # ----------------------------------------------------

        prevention_specific = [
            "vector control",
            "mosquito control",
            "mosquito breeding",
            "mosquito breeding sites",
            "eliminate mosquito breeding",
            "eliminate breeding sites",
            "remove stagnant water",
            "standing water",
            "water containers",
            "insect repellent",
            "mosquito repellent",
            "insecticide",
            "larvicide",
            "larval control",
            "bed net",
            "mosquito net",
            "window screens",
            "door screens",
            "prevent mosquito bites",
            "prevent mosquito transmission",
            "aedes aegypti",
            "source reduction",
            "environmental management",
            "empty and scrub containers",
            "cover water storage containers",
            "dispose of discarded containers",
            "remove mosquito habitats"
        ]

        existing_prevention = [
            indicator
            for indicator in PREVENTION_INDICATORS
            if normalize_text(indicator) not in {
                "prevention",
                "prevent",
                "preventive",
                "vaccine",
                "vaccination"
            }
        ]

        prevention_matches = unique(
            matches(prevention_specific)
            + matches(existing_prevention)
        )

        # ----------------------------------------------------
        # DOCUMENT QUALITY CLASSIFICATION
        # ----------------------------------------------------

        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        front_matter_indicators = [
            "all rights reserved",
            "copyright",
            "isbn",
            "issn",
            "www.",
            "fax:",
            "email:",
            "printed in",
            "second edition",
            "third edition"
        ]

        reference_headings = [
            "bibliography",
            "references",
            "reference list",
            "list of references"
        ]

        glossary_indicators = [
            "abbreviations",
            "glossary",
            "list of abbreviations"
        ]

        toc_indicators = [
            "table of contents",
            "contents",
            "list of tables",
            "list of figures"
        ]

        is_front_matter = any(
            phrase in normalized_text
            for phrase in front_matter_indicators
        )

        has_reference_heading = any(
            phrase in normalized_text
            for phrase in reference_headings
        )

        has_glossary_heading = any(
            phrase in normalized_text
            for phrase in glossary_indicators
        )

        has_toc_heading = any(
            phrase in normalized_text
            for phrase in toc_indicators
        )

        # ----------------------------------------------------
        # DETECT REFERENCE-LIKE CONTENT
        # ----------------------------------------------------

        reference_metadata_count = 0
        reference_year_count = 0

        for line in lines:

            lower_line = line.lower()

            metadata_terms = [
                "et al.",
                "journal",
                "doi:",
                "vol.",
                "pp.",
                "clinical infectious diseases",
                "new england journal",
                "journal of pediatrics",
                "bulletin"
            ]

            if any(
                term in lower_line
                for term in metadata_terms
            ):
                reference_metadata_count += 1

            tokens = lower_line.split()

            if any(
                token.strip(".,;:()[]")
                .isdigit()
                and 1900 <= int(
                    token.strip(".,;:()[]")
                ) <= 2099
                for token in tokens
                if token.strip(".,;:()[]").isdigit()
            ):
                reference_year_count += 1

        is_reference = (
            has_reference_heading
            or (
                reference_metadata_count >= 2
                and reference_year_count >= 2
            )
            or (
                "et al." in normalized_text
                and reference_year_count >= 2
            )
        )

        # ----------------------------------------------------
        # DETECT GLOSSARY / ABBREVIATION CONTENT
        # ----------------------------------------------------

        abbreviation_lines = 0

        for line in lines:

            tokens = line.split()

            if len(tokens) < 2:
                continue

            first = tokens[0].strip(".,:;()[]")

            uppercase_count = sum(
                1 for char in first
                if char.isupper()
            )

            if (
                2 <= uppercase_count <= 8
                and len(first) <= 8
                and len(tokens) <= 8
            ):
                abbreviation_lines += 1

        is_glossary = (
            has_glossary_heading
            or abbreviation_lines >= 5
        )

        # ----------------------------------------------------
        # DETECT TABLE OF CONTENTS
        # ----------------------------------------------------

        chapter_lines = sum(
            1
            for line in lines
            if (
                line.lower().startswith("chapter ")
                or line.lower().startswith("annex ")
            )
        )

        is_toc = (
            has_toc_heading
            or chapter_lines >= 4
        )

        # ----------------------------------------------------
        # ONTOLOGY ASSOCIATION CLASSIFICATION
        # ----------------------------------------------------

        text_matched_concepts = []
        chunk_linked_concepts = []
        clinically_relevant_concepts = []

        for association in associations:

            canonical = (
                association.get("canonical_name") or ""
            )

            mentions = ensure_list(
                association.get("mentions")
            )

            category = (
                association.get("ontology_class")
                or "Unknown"
            )

            canonical_match = bool(
                canonical
                and phrase_in_text(
                    canonical,
                    normalized_text
                )
            )

            matched_mentions = []

            for mention in mentions:

                mention_text = str(mention).strip()

                if (
                    mention_text
                    and phrase_in_text(
                        mention_text,
                        normalized_text
                    )
                ):
                    matched_mentions.append(
                        mention_text
                    )

            generic = (
                normalize_text(canonical)
                in GENERIC_CONCEPTS
            )

            text_matched = (
                canonical_match
                or bool(matched_mentions)
            )

            if text_matched:

                verified = {
                    **association,
                    "association_type": "TEXT_MATCHED",
                    "text_matched": True,
                    "canonical_name_found": canonical_match,
                    "matched_mentions": unique(
                        matched_mentions
                    ),
                    "is_generic_concept": generic,
                    "intent_relevant": (
                        category in relevant_categories
                    )
                }

                text_matched_concepts.append(verified)

                if (
                    not generic
                    and category in relevant_categories
                ):
                    clinically_relevant_concepts.append(
                        verified
                    )

            else:

                chunk_linked_concepts.append({
                    **association,
                    "association_type": "CHUNK_LINKED",
                    "text_matched": False,
                    "canonical_name_found": False,
                    "matched_mentions": [],
                    "is_generic_concept": generic,
                    "intent_relevant": (
                        category in relevant_categories
                    )
                })

        # ----------------------------------------------------
        # RELEVANCE SCORING
        # ----------------------------------------------------

        score = 0.0

        score += capped_count(
            matched_terms, 10
        ) * 2.0

        if (
            query_normalized
            and len(query_normalized) > 5
            and phrase_in_text(
                query_normalized,
                normalized_text
            )
        ):
            score += 5.0

        if "symptom" in intents:
            score += capped_count(symptom_matches) * 2.5
            score += capped_count(warning_matches) * 3.0

        if "management" in intents:
            score += capped_count(management_matches) * 2.5
            score += capped_count(monitoring_matches, 5) * 1.0

        if "laboratory" in intents:
            score += capped_count(laboratory_matches) * 3.0

        if "diagnosis" in intents:
            score += capped_count(diagnosis_matches) * 3.0
            score += capped_count(laboratory_matches) * 1.5
            score += capped_count(warning_matches) * 2.0
            score += capped_count(severe_matches) * 2.5

        if "prevention" in intents:
            score += capped_count(prevention_matches) * 3.0

        if "condition" in intents:
            score += capped_count(severe_matches) * 2.0

        if "geographic" in intents:

            geographic_matches = matches([
                "geographic distribution",
                "mosquito species",
                "vector",
                "endemic region",
                "transmission"
            ])

            score += capped_count(
                geographic_matches
            ) * 2.0

        score += capped_count(severe_matches) * 1.0

        score += (
            min(len(clinically_relevant_concepts), 5)
            * 1.5
        )

        # ----------------------------------------------------
        # QUALITY PENALTIES
        # ----------------------------------------------------

        if is_front_matter:
            score -= 8.0

        if is_reference:
            score -= 15.0

        if is_glossary:
            score -= 12.0

        if is_toc:
            score -= 12.0

        word_count = len(normalized_text.split())

        if word_count < 15:
            score -= 3.0

        # ----------------------------------------------------
        # EVIDENCE CLASSIFICATION
        # ----------------------------------------------------

        has_clinical_indicators = any([
            warning_matches,
            management_matches,
            laboratory_matches,
            diagnosis_matches,
            prevention_matches,
            severe_matches,
            symptom_matches,
            monitoring_matches
        ])

        if clinically_relevant_concepts:
            evidence_strength = "INTENT_RELEVANT_TEXT_MATCH"

        elif has_clinical_indicators:
            evidence_strength = "CLINICAL_INDICATOR_TEXT_MATCH"

        elif text_matched_concepts:
            evidence_strength = "TEXT_MATCH_ONLY"

        elif matched_terms:
            evidence_strength = "LEXICAL_CONTEXT_MATCH"

        elif chunk_linked_concepts:
            evidence_strength = "ONTOLOGY_ASSOCIATION_ONLY"

        else:
            evidence_strength = "WEAK_CONTEXT_MATCH"

        # ----------------------------------------------------
        # RETURN EVIDENCE
        # ----------------------------------------------------

        return {
            **chunk,

            "matched_terms": matched_terms,

            "relevance_score": round(
                max(score, 0.0), 3
            ),

            "query_intents": sorted(intents),

            "warning_indicators": warning_matches,
            "severe_dengue_indicators": severe_matches,
            "management_indicators": management_matches,
            "laboratory_indicators": laboratory_matches,
            "monitoring_indicators": monitoring_matches,
            "prevention_indicators": prevention_matches,
            "diagnosis_indicators": diagnosis_matches,
            "symptom_indicators": symptom_matches,

            "ontology_associations": associations,
            "text_matched_concepts": text_matched_concepts,
            "chunk_linked_concepts": chunk_linked_concepts,

            "clinically_relevant_concepts": (
                clinically_relevant_concepts
            ),

            "matched_concepts": text_matched_concepts,

            "evidence_strength": evidence_strength,

            "is_front_matter": is_front_matter,
            "is_reference": is_reference,
            "is_glossary": is_glossary,
            "is_toc": is_toc
        }


    # ========================================================
    # RETRIEVE RANKED EVIDENCE
    # ========================================================

    def _retrieve_ranked_evidence(
        self,
        query: str,
        limit: int = DEFAULT_LIMIT,
        allowed_classes: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:

        terms = self._extract_terms(query)

        if not terms:
            return []

        # ----------------------------------------------------
        # 1. ONTOLOGY CONCEPT RETRIEVAL
        # ----------------------------------------------------

        ontology_concepts = (
            self._find_ontology_matches(
                query,
                limit=30
            )
        )

        # ----------------------------------------------------
        # 2. ONTOLOGY-LINKED CHUNKS
        # ----------------------------------------------------

        ontology_chunks = (
            self._fetch_ontology_chunks(
                ontology_concepts,
                limit=MAX_EVIDENCE_CHUNKS
            )
        )

        # ----------------------------------------------------
        # 3. LEXICAL CHUNKS
        # ----------------------------------------------------

        lexical_chunks = (
            self._fetch_lexical_chunks(
                query,
                terms,
                limit=MAX_EVIDENCE_CHUNKS
            )
        )

        # ----------------------------------------------------
        # 4. MERGE AND DEDUPLICATE
        # ----------------------------------------------------

        merged = {}

        for chunk in ontology_chunks + lexical_chunks:

            chunk_id = (
                chunk.get("chunk_id")
                or chunk.get("alternate_chunk_id")
                or chunk.get("chunk_name")
            )

            document_path = (
                chunk.get("document_path") or ""
            )

            key = (
                str(document_path),
                str(chunk_id)
            )

            if key not in merged:

                merged[key] = chunk

            else:

                existing = merged[key]

                existing["matched_terms"] = unique_strings(
                    (existing.get("matched_terms") or [])
                    + (chunk.get("matched_terms") or [])
                )

                existing["matched_concepts"] = (
                    existing.get("matched_concepts") or []
                ) + (
                    chunk.get("matched_concepts") or []
                )

                for field in [
                    "document",
                    "source",
                    "document_path",
                    "text",
                    "chunk_name",
                    "chunk_id",
                    "alternate_chunk_id"
                ]:

                    if (
                        not existing.get(field)
                        and chunk.get(field)
                    ):
                        existing[field] = chunk[field]

        candidates = list(merged.values())

        if not candidates:
            return []

        # ----------------------------------------------------
        # 5. FETCH ASSOCIATIONS IN ONE BATCH
        # ----------------------------------------------------

        association_map = (
            self._fetch_chunk_associations_batch(
                candidates
            )
        )

        # ----------------------------------------------------
        # 6. SCORE CANDIDATES
        # ----------------------------------------------------

        scored = []

        for chunk in candidates:

            associations = (
                self._concept_chunk_associations(
                    chunk,
                    association_map
                )
            )

            result = self._score_document_chunk(
                query,
                terms,
                chunk,
                associations,
                allowed_classes
            )

            # Require actual lexical evidence.

            if not result.get("matched_terms"):
                continue

            if (
                result["relevance_score"]
                <= MIN_EVIDENCE_SCORE
            ):
                continue

            # Exclude non-clinical document sections.

            if any([
                result.get("is_front_matter"),
                result.get("is_reference"),
                result.get("is_glossary"),
                result.get("is_toc")
            ]):
                continue

            scored.append(result)

        # ----------------------------------------------------
        # 7. SORT BY EVIDENCE RELEVANCE
        # ----------------------------------------------------

        scored.sort(
            key=lambda item: (
                item["relevance_score"],

                len(
                    item.get(
                        "clinically_relevant_concepts", []
                    )
                ),

                len(
                    item.get("warning_indicators", [])
                ),

                len(
                    item.get("management_indicators", [])
                ),

                len(
                    item.get("laboratory_indicators", [])
                ),

                len(
                    item.get("matched_terms", [])
                )
            ),
            reverse=True
        )

        return scored[:limit]


    # ========================================================
    # DOCUMENT EVIDENCE
    # ========================================================

    def retrieve_document_evidence(
        self,
        query: str,
        limit: int = DEFAULT_LIMIT
    ) -> List[Dict[str, Any]]:

        return self._retrieve_ranked_evidence(
            query,
            limit=limit
        )

    # ========================================================
    # RELATED CONDITIONS
    # ========================================================

    def retrieve_related_conditions(
        self,
        query: str,
        limit: int = DEFAULT_LIMIT
    ) -> List[Dict[str, Any]]:

        ontology_results = (
            self._find_ontology_matches(
                query,
                limit=ONTOLOGY_LIMIT
            )
        )

        allowed = {
            "Disease",
            "Complication"
        }

        return [
            item
            for item in ontology_results
            if (
                item.get("ontology_class") in allowed
                and not item.get("is_generic_concept")
            )
        ][:limit]

    # ========================================================
    # RELATED SYMPTOMS / WARNING SIGNS
    # ========================================================

    def retrieve_related_symptoms(
        self,
        query: str,
        limit: int = DEFAULT_LIMIT
    ) -> List[Dict[str, Any]]:

        candidate_limit = min(
            MAX_EVIDENCE_CHUNKS,
            max(limit * 3, 30)
        )

        candidates = (
            self._retrieve_ranked_evidence(
                query,
                limit=candidate_limit,
                allowed_classes=[
                    "Symptom",
                    "Sign"
                ]
            )
        )

        results = []

        for item in candidates:

            has_symptom_evidence = bool(
                item.get("symptom_indicators")
                or item.get("warning_indicators")
            )

            has_text_verified_symptom = any(
                concept.get("ontology_class")
                in {"Symptom", "Sign"}
                for concept in (
                    item.get(
                        "clinically_relevant_concepts"
                    ) or []
                )
            )

            if (
                has_symptom_evidence
                or has_text_verified_symptom
            ):
                results.append(item)

        return results[:limit]

    # ========================================================
    # MEDICATION EVIDENCE
    # ========================================================

    def retrieve_medications(
        self,
        query: str,
        limit: int = DEFAULT_LIMIT
    ) -> List[Dict[str, Any]]:

        ontology_results = (
            self._find_ontology_matches(
                query,
                limit=ONTOLOGY_LIMIT
            )
        )

        return [
            item
            for item in ontology_results
            if (
                item.get("ontology_class") == "Medication"
                and not item.get("is_generic_concept")
            )
        ][:limit]

    # ========================================================
    # TREATMENT EVIDENCE
    # ========================================================

    def retrieve_treatments(
        self,
        query: str,
        limit: int = DEFAULT_LIMIT
    ) -> List[Dict[str, Any]]:

        candidates = (
            self._retrieve_ranked_evidence(
                query,
                limit=MAX_EVIDENCE_CHUNKS,
                allowed_classes=[
                    "Treatment",
                    "PreventionMethod",
                    "Medication"
                ]
            )
        )

        results = []

        for item in candidates:

            has_treatment_evidence = bool(
                item.get("management_indicators")
            )

            has_treatment_concept = any(
                concept.get("ontology_class")
                in {
                    "Treatment",
                    "PreventionMethod"
                }
                for concept in (
                    item.get(
                        "clinically_relevant_concepts"
                    ) or []
                )
            )

            if (
                has_treatment_evidence
                or has_treatment_concept
            ):
                results.append(item)

        return results[:limit]

    # ========================================================
    # LABORATORY EVIDENCE
    # ========================================================

    def retrieve_laboratory_evidence(
        self,
        query: str,
        limit: int = DEFAULT_LIMIT
    ) -> List[Dict[str, Any]]:

        candidates = (
            self._retrieve_ranked_evidence(
                query,
                limit=MAX_EVIDENCE_CHUNKS,
                allowed_classes=[
                    "LaboratoryTest",
                    "DiagnosticTest"
                ]
            )
        )

        results = []

        for item in candidates:

            has_lab_evidence = bool(
                item.get("laboratory_indicators")
            )

            has_lab_concept = any(
                concept.get("ontology_class")
                in {
                    "LaboratoryTest",
                    "DiagnosticTest"
                }
                for concept in (
                    item.get(
                        "clinically_relevant_concepts"
                    ) or []
                )
            )

            if (
                has_lab_evidence
                or has_lab_concept
            ):
                results.append(item)

        return results[:limit]

    # ========================================================
    # PREVENTION EVIDENCE
    # ========================================================

    def retrieve_prevention_evidence(
        self,
        query: str,
        limit: int = DEFAULT_LIMIT
    ) -> List[Dict[str, Any]]:

        candidates = (
            self._retrieve_ranked_evidence(
                query,
                limit=MAX_EVIDENCE_CHUNKS,
                allowed_classes=[
                    "PreventionMethod"
                ]
            )
        )

        results = []

        for item in candidates:

            if item.get("prevention_indicators"):
                results.append(item)

        return results[:limit]

    # ========================================================
    # DIAGNOSIS EVIDENCE
    # ========================================================

    def retrieve_diagnosis_evidence(
        self,
        query: str,
        limit: int = DEFAULT_LIMIT
    ) -> List[Dict[str, Any]]:

        candidates = (
            self._retrieve_ranked_evidence(
                query,
                limit=MAX_EVIDENCE_CHUNKS,
                allowed_classes=[
                    "DiagnosticTest",
                    "LaboratoryTest",
                    "Disease"
                ]
            )
        )

        results = []

        for item in candidates:

            if (
                item.get("diagnosis_indicators")
                or item.get("laboratory_indicators")
            ):
                results.append(item)

        return results[:limit]
    
    def retrieve_relationships_for_concepts(
        self,
        seed_ids: List[str],
        limit: int = 60
    ) -> List[Dict[str, Any]]:
        """
        Retrieve evidence-backed ontology relationships connected
        to concepts identified in retrieved document chunks.

        Read-only Neo4j retrieval.
        Relationships remain unvalidated unless explicitly approved.
        """

        cuis = []

        for value in seed_ids:
            if value is None:
                continue

            cui = str(value).strip().upper()

            if "::" in cui:
                cui = cui.rsplit("::", 1)[-1]

            if cui.startswith("C") and cui not in cuis:
                cuis.append(cui)

        if not cuis:
            return []

        cypher = """
        MATCH (source:OntologyConcept)-[r]->(target:OntologyConcept)

        WHERE
          (source.cui IN $cuis OR target.cui IN $cuis)
          AND type(r) <> 'SAME_AS'

        RETURN
            source.cui AS source_id,
            coalesce(source.canonical_name, source.name) AS source_name,

            target.cui AS target_id,
            coalesce(target.canonical_name, target.name) AS target_name,

            coalesce(r.relation_type, type(r)) AS relationship,
            type(r) AS stored_relationship_type,

            r.evidence_json AS evidence_json,
            r.confidence AS confidence,
            r.validation_status AS validation_status

        LIMIT $query_limit
        """

        rows = self._execute(
            cypher,
            {
                "cuis": cuis,
                "query_limit": max(limit * 5, limit)
            }
        )

        results = []
        seen = set()

        for row in rows:

            raw_evidence = row.get("evidence_json")

            if isinstance(raw_evidence, str):
                try:
                    evidence_items = json.loads(raw_evidence)
                except (json.JSONDecodeError, TypeError):
                    continue

            elif isinstance(raw_evidence, list):
                evidence_items = raw_evidence

            elif isinstance(raw_evidence, dict):
                evidence_items = [raw_evidence]

            else:
                continue

            if isinstance(evidence_items, dict):
                evidence_items = [evidence_items]

            if not isinstance(evidence_items, list):
                continue

            for evidence_item in evidence_items:

                if not isinstance(evidence_item, dict):
                    continue

                sentence = str(
                    evidence_item.get("sentence")
                    or evidence_item.get("evidence_sentence")
                    or evidence_item.get("text")
                    or ""
                ).strip()

                if not sentence:
                    continue

                source_id = row.get("source_id")
                target_id = row.get("target_id")
                relationship = row.get("relationship")

                # Deduplicate SEMANTIC_RELATION and typed copies.
                evidence_key = (
                    source_id,
                    relationship,
                    target_id,
                    evidence_item.get("chunk_id"),
                    sentence
                )

                if evidence_key in seen:
                    continue

                seen.add(evidence_key)

                results.append({
                    "source_id": source_id,
                    "source_name": row.get("source_name") or source_id,
                    "target_id": target_id,
                    "target_name": row.get("target_name") or target_id,
                    "relationship": relationship,
                    "evidence_sentence": sentence,
                    "evidence_phrase": evidence_item.get("phrase", ""),
                    "evidence_chunk_id": evidence_item.get("chunk_id"),
                    "source_path": evidence_item.get("source_path", ""),
                    "source_linking_score": evidence_item.get(
                        "source_linking_score"
                    ),
                    "target_linking_score": evidence_item.get(
                        "target_linking_score"
                    ),
                    "candidate_status": "requires_medical_validation",
                    "relationship_confidence": row.get("confidence"),
                    "validation_status": row.get("validation_status"),
                    "stored_relationship_type": row.get(
                        "stored_relationship_type"
                    )
                })

                if len(results) >= limit:
                    return results

        return results

    # ========================================================
    # ONTOLOGY EVIDENCE
    # ========================================================

    def retrieve_ontology_evidence(
        self,
        query: str,
        limit: int = DEFAULT_LIMIT
    ) -> List[Dict[str, Any]]:

        results = (
            self._find_ontology_matches(
                query,
                limit=limit
            )
        )

        cypher = """
        MATCH (o:OntologyConcept)

        WHERE o.cui IN $cuis

        OPTIONAL MATCH
            (o)-[r:SEMANTIC_RELATION]-(related)

        RETURN
            o.cui AS cui,

            collect(
                DISTINCT CASE
                    WHEN related IS NOT NULL THEN {
                        name: coalesce(
                            related.canonical_name,
                            related.name
                        ),

                        cui: related.cui,

                        ontology_class:
                            related.ontology_class,

                        relationship:
                            coalesce(
                                r.relation_type,
                                type(r)
                            ),

                        confidence:
                            r.confidence,

                        validation_status:
                            r.validation_status
                    }

                    ELSE null
                END
            ) AS related_concepts
        """

        cuis = [
            item.get("cui")
            for item in results
            if item.get("cui")
        ]

        related_map = {}

        if cuis:

            relation_rows = self._execute(
                cypher,
                {"cuis": cuis}
            )

            for row in relation_rows:

                related_map[
                    row.get("cui")
                ] = [
                    value
                    for value in (
                        row.get("related_concepts") or []
                    )
                    if value is not None
                ]

        for item in results:

            item["related_concepts"] = (
                related_map.get(
                    item.get("cui"),
                    []
                )
            )

            item["validated_related_concepts"] = [
                relation
                for relation in item["related_concepts"]
                if normalize_text(
                    relation.get("validation_status")
                ) in {
                    "validated",
                    "approved"
                }
            ]

        return results

    # ========================================================
    # SINGLE CHUNK ONTOLOGY ASSOCIATIONS
    # ========================================================

    def retrieve_chunk_ontology_associations(
        self,
        chunk_id: str
    ) -> List[Dict[str, Any]]:

        cypher = """
        MATCH (o:OntologyConcept)

        WHERE toString($chunk_id) IN
            [
                x IN coalesce(o.chunk_ids, [])
                | toString(x)
            ]

        RETURN
            o.canonical_name AS canonical_name,
            o.cui AS cui,
            o.ontology_class AS ontology_class,
            o.semantic_types AS semantic_types,
            o.mentions AS mentions,
            o.best_score AS best_score

        ORDER BY o.best_score DESC

        LIMIT 100
        """

        rows = self._execute(
            cypher,
            {
                "chunk_id": str(chunk_id)
            }
        )

        results = []

        for concept in rows:

            results.append({

                "canonical_name": concept.get(
                    "canonical_name"
                ),

                "cui": concept.get("cui"),

                "ontology_class": concept.get(
                    "ontology_class"
                ),

                "semantic_types": ensure_list(
                    concept.get("semantic_types")
                ),

                "mentions": ensure_list(
                    concept.get("mentions")
                ),

                "best_score": concept.get(
                    "best_score"
                ),

                "chunk_id": str(chunk_id),

                "association_type": "CHUNK_LINKED",

                "text_matched": False
            })

        return results

    # ========================================================
    # COMPLETE MEDICAL CONTEXT
    # ========================================================

    def retrieve_medical_context(
        self,
        query: str,
        limit: int = DEFAULT_LIMIT
    ) -> Dict[str, Any]:

        print(
            "\n========== MEDICAL GRAPH RETRIEVAL =========="
        )

        print("Query:", query)

        intents = self._detect_query_intents(
            query
        )

        results = {

            "query": query,

            "query_intents": sorted(intents),

            "medical_entities":
                self.search_medical_entities(
                    query,
                    limit
                ),

            "document_evidence":
                self.retrieve_document_evidence(
                    query,
                    limit
                ),

            "related_conditions":
                self.retrieve_related_conditions(
                    query,
                    limit
                ),

            "related_symptoms":
                self.retrieve_related_symptoms(
                    query,
                    limit
                ),

            "medication_evidence":
                self.retrieve_medications(
                    query,
                    limit
                ),

            "treatment_evidence":
                self.retrieve_treatments(
                    query,
                    limit
                ),

            "laboratory_evidence":
                self.retrieve_laboratory_evidence(
                    query,
                    limit
                ),

            "diagnosis_evidence":
                self.retrieve_diagnosis_evidence(
                    query,
                    limit
                ),

            "prevention_evidence":
                self.retrieve_prevention_evidence(
                    query,
                    limit
                ),

            "ontology_evidence":
                self.retrieve_ontology_evidence(
                    query,
                    limit
                )
        }

        print(
            "\n========== RETRIEVAL SUMMARY =========="
        )

        for key, value in results.items():

            if isinstance(value, list):

                print(
                    f"{key}: {len(value)} results"
                )

        return results


# ============================================================
# PRINT DOCUMENT EVIDENCE
# ============================================================

def print_document_evidence(
    items: List[Dict[str, Any]]
) -> None:

    print(
        "\n========== DOCUMENT EVIDENCE =========="
    )

    if not items:

        print("No document evidence found.")

        return

    for index, item in enumerate(
        items,
        start=1
    ):

        print("\n" + "=" * 75)

        print(f"RESULT {index}")

        print("=" * 75)

        print("Document:", item.get("document"))

        print(
            "Document Path:",
            item.get("document_path")
        )

        print("Chunk:", item.get("chunk_name"))

        print("Chunk ID:", item.get("chunk_id"))

        print("Source:", item.get("source"))

        print(
            "Relevance Score:",
            item.get("relevance_score")
        )

        print(
            "Evidence Strength:",
            item.get("evidence_strength")
        )

        print(
            "Query Intents:",
            item.get("query_intents")
        )

        print(
            "Matched Terms:",
            item.get("matched_terms")
        )

        print(
            "Warning Indicators:",
            item.get("warning_indicators")
        )

        print(
            "Severe Disease Indicators:",
            item.get("severe_dengue_indicators")
        )

        print(
            "Management Indicators:",
            item.get("management_indicators")
        )

        print(
            "Laboratory Indicators:",
            item.get("laboratory_indicators")
        )

        print(
            "Diagnosis Indicators:",
            item.get("diagnosis_indicators")
        )

        print(
            "Prevention Indicators:",
            item.get("prevention_indicators")
        )

        print(
            "Monitoring Indicators:",
            item.get("monitoring_indicators")
        )

        # ----------------------------------------------------
        # TEXT-MATCHED CONCEPTS
        # ----------------------------------------------------

        print("\nText-Matched Medical Concepts:")

        concepts = (
            item.get("text_matched_concepts") or []
        )

        if not concepts:

            print("No text-matched concepts.")

        else:

            for concept in concepts:

                print(
                    "  Concept:",
                    concept.get("canonical_name")
                )

                print(
                    "  CUI:",
                    concept.get("cui")
                )

                print(
                    "  Category:",
                    concept.get("ontology_class")
                )

                print(
                    "  Canonical Name Found:",
                    concept.get("canonical_name_found")
                )

                print(
                    "  Matched Mentions:",
                    concept.get("matched_mentions")
                )

                print(
                    "  Intent Relevant:",
                    concept.get("intent_relevant")
                )

        # ----------------------------------------------------
        # CHUNK-LINKED CONCEPTS
        # ----------------------------------------------------

        print(
            "\nChunk-Linked Concepts (Not Text Verified):"
        )

        linked = (
            item.get("chunk_linked_concepts") or []
        )

        if not linked:

            print("No additional chunk-linked concepts.")

        else:

            for concept in linked:

                print(
                    "  Concept:",
                    concept.get("canonical_name")
                )

                print(
                    "  CUI:",
                    concept.get("cui")
                )

                print(
                    "  Category:",
                    concept.get("ontology_class")
                )

                print(
                    "  Association Status: CHUNK_LINKED"
                )

        # ----------------------------------------------------
        # DOCUMENT TEXT
        # ----------------------------------------------------

        print("\nDocument Text:")

        print(
            item.get("text")
            or "[No text stored]"
        )


# ============================================================
# PRINT GENERAL RESULT SECTION
# ============================================================

def print_result_section(
    heading: str,
    items: List[Dict[str, Any]],
    fields: List[str]
) -> None:

    print(
        f"\n========== {heading} =========="
    )

    if not items:

        print("No results found.")

        return

    for index, item in enumerate(
        items,
        start=1
    ):

        print(f"\n{index}.")

        for field in fields:

            print(
                f"{field}: {item.get(field)}"
            )


# ============================================================
# ONTOLOGY CHUNK ASSOCIATION TEST
# ============================================================

def test_ontology_chunk_associations(
    retriever: Neo4jMedicalRetriever
) -> None:

    print(
        "\n========== ONTOLOGY CHUNK ASSOCIATION TEST =========="
    )

    test_chunk_ids = [
        "179",
        "180",
        "174",
        "105"
    ]

    for chunk_id in test_chunk_ids:

        print(
            f"\nChunk ID: {chunk_id}"
        )

        associations = (
            retriever.retrieve_chunk_ontology_associations(
                chunk_id
            )
        )

        if not associations:

            print("No ontology associations.")

            continue

        for association in associations:

            print(
                "Concept:",
                association.get("canonical_name")
            )

            print(
                "CUI:",
                association.get("cui")
            )

            print(
                "Category:",
                association.get("ontology_class")
            )

            print(
                "Association:",
                association.get("association_type")
            )


# ============================================================
# MULTI-QUERY RETRIEVAL TEST
# ============================================================

def test_multiple_medical_queries(
    retriever: Neo4jMedicalRetriever
) -> None:

    test_queries = [

        "What are the symptoms of Dengue?",

        "What are the warning signs of Dengue?",

        "How is Dengue diagnosed?",

        "What is the treatment and management of Dengue?",

        "What laboratory investigations are required for Dengue?",

        "What are the complications of Dengue?",

        "How can Dengue be prevented?",

        "What are the symptoms and treatment of Malaria?",

        "How is Tuberculosis diagnosed?",

        "What are the complications of Diabetes?"
    ]

    print(
        "\n========== MULTI-QUERY RETRIEVAL TEST =========="
    )

    for question in test_queries:

        print("\n" + "#" * 80)

        print("QUESTION:", question)

        print("#" * 80)

        evidence = retriever.retrieve_medical_context(
            question,
            limit=5
        )

        print("\nTop Document Evidence:")

        for item in evidence["document_evidence"]:

            print(
                "Document:",
                item.get("document")
            )

            print(
                "Chunk ID:",
                item.get("chunk_id")
            )

            print(
                "Score:",
                item.get("relevance_score")
            )

            print(
                "Evidence:",
                item.get("evidence_strength")
            )

            print(
                "Matched Terms:",
                item.get("matched_terms")
            )

            print("-" * 60)


# ============================================================
# MAIN EXECUTION
# ============================================================


# ============================================================
# INTERACTIVE MEDICAL GRAPH RAG QUERY INTERFACE
# ============================================================

if __name__ == "__main__":

    retriever = None

    try:

        retriever = Neo4jMedicalRetriever()

        print("\n" + "=" * 75)
        print("       MEDICAL GRAPH RAG - INTERACTIVE RETRIEVAL")
        print("=" * 75)

        print("\nNeo4j graph connected successfully.")
        print("Enter a medical question to retrieve relevant evidence.")
        print("Type 'exit' to close the application.")

        while True:

            print("\n" + "-" * 75)

            question = input("\nEnter your medical question: ").strip()

            if question.lower() in {"exit", "quit"}:
                break

            if not question:
                print("Please enter a valid question.")
                continue

            evidence = retriever.retrieve_medical_context(
                question,
                limit=10
            )

            print_document_evidence(
                evidence.get("document_evidence", [])
            )

            print_result_section(
                "RELATED SYMPTOMS",
                evidence.get("related_symptoms", []),
                [
                    "document",
                    "chunk_id",
                    "relevance_score",
                    "symptom_indicators",
                    "warning_indicators",
                    "text"
                ]
            )

            print_result_section(
                "TREATMENT EVIDENCE",
                evidence.get("treatment_evidence", []),
                [
                    "document",
                    "chunk_id",
                    "relevance_score",
                    "management_indicators",
                    "text"
                ]
            )

            print_result_section(
                "DIAGNOSIS EVIDENCE",
                evidence.get("diagnosis_evidence", []),
                [
                    "document",
                    "chunk_id",
                    "relevance_score",
                    "diagnosis_indicators",
                    "laboratory_indicators",
                    "text"
                ]
            )

            print_result_section(
                "LABORATORY EVIDENCE",
                evidence.get("laboratory_evidence", []),
                [
                    "document",
                    "chunk_id",
                    "relevance_score",
                    "laboratory_indicators",
                    "text"
                ]
            )

            print_result_section(
                "PREVENTION EVIDENCE",
                evidence.get("prevention_evidence", []),
                [
                    "document",
                    "chunk_id",
                    "relevance_score",
                    "prevention_indicators",
                    "text"
                ]
            )

            print_result_section(
                "RELATED CONDITIONS",
                evidence.get("related_conditions", []),
                [
                    "canonical_name",
                    "cui",
                    "ontology_class",
                    "relevance_score"
                ]
            )

            print("\nRetrieval completed.")

    except Exception as error:

        print("\nRetrieval error:", repr(error))

        raise

    finally:

        if retriever is not None:

            retriever.close()

            print("\nNeo4j connection closed.")