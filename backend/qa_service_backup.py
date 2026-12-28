import os
import uuid
import base64
import requests
import json
import re

from pathlib import Path
from functools import lru_cache

from dotenv import load_dotenv
import faiss
import ollama
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

GENERATED_IMAGES_DIR = ROOT / "static" / "generated_images"
GENERATED_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

BACKEND_PUBLIC_URL = os.getenv(
    "BACKEND_PUBLIC_URL",
    "http://localhost:8000"
).rstrip("/")

MODEL_NAME = "pritamdeka/S-PubMedBert-MS-MARCO"
OLLAMA_MODEL = "qwen2.5:7b"

INDEX_FILE = ROOT / "medical_clinical_faiss.index"
CHUNKS_FILE = ROOT / "medical_clinical_chunks.json"
GRAPH_FILE = ROOT / "medical_graph.json"
CLINICAL_GRAPH_FILE = ROOT / "medical_knowledge_graph.json"

FINAL_SOURCE_COUNT = 4
CANDIDATE_COUNT = 50
GRAPH_HOPS = 1
MAX_GRAPH_CONTEXT = 20

# Ignore graph edges below this score.
# A high score does not prove clinical relevance.
MIN_GRAPH_SCORE = 0.70


# ---------------------------------------------------------
# INDIAN DENGUE STATISTICS CONFIGURATION
# ---------------------------------------------------------

INDIA_TERMS = {
    "india",
    "indian",
    "andhra pradesh",
    "state-wise",
    "state wise",
    "national total",
    "across states",
    "in the country",
    "indian government",
    "ncvbdc",
}

STATISTICS_TERMS = {
    "statistics",
    "case",
    "cases",
    "death",
    "deaths",
    "number",
    "numbers",
    "how many",
    "year-wise",
    "year wise",
    "annual",
    "total",
    "latest",
    "current",
    "trend",
    "data",
    "figures",
    "reported",
}

INDIAN_STATES = [
    "Andhra Pradesh",
    "Arunachal Pradesh",
    "Assam",
    "Bihar",
    "Chhattisgarh",
    "Goa",
    "Gujarat",
    "Haryana",
    "Himachal Pradesh",
    "Jharkhand",
    "Karnataka",
    "Kerala",
    "Madhya Pradesh",
    "Maharashtra",
    "Manipur",
    "Meghalaya",
    "Mizoram",
    "Nagaland",
    "Odisha",
    "Punjab",
    "Rajasthan",
    "Sikkim",
    "Tamil Nadu",
    "Telangana",
    "Tripura",
    "Uttar Pradesh",
    "Uttarakhand",
    "West Bengal",
]


# ---------------------------------------------------------
# TEXT NORMALIZATION
# ---------------------------------------------------------

def normalise(value):
    """Normalize text for comparisons."""
    return re.sub(
        r"[^a-z0-9]+",
        " ",
        str(value).lower()
    ).strip()
def normalize_cui(value):
    """Normalize ontology IDs for matching across graphs."""

    value = str(value).strip()

    if value.startswith("mesh::"):
        return value.split("::", 1)[1]

    return value


def normalize_document_path(value):
    """
    Normalize a document path for graph ID matching.

    Handles:
    - Uppercase/lowercase differences
    - Windows backslashes
    - Forward slashes
    - Leading ./ characters
    """
    if not value:
        return ""

    path = str(value).strip()
    path = path.replace("\\", "/").lower()

    while path.startswith("./"):
        path = path[2:]

    return path.strip("/")


def build_chunk_node_id(chunk):
    """
    Build the exact DocumentChunk ID used by medical_graph.json.

    Expected format:
    chunk::{source}::{document_path}::{chunk_id}
    """
    if not isinstance(chunk, dict):
        return None

    source_name = str(
        chunk.get("source") or ""
    ).strip().lower()

    document_path = normalize_document_path(
        chunk.get("document_path")
    )

    chunk_id = chunk.get("chunk_id")

    if (
        not source_name
        or not document_path
        or chunk_id is None
    ):
        return None

    return (
        f"chunk::{source_name}::"
        f"{document_path}::{chunk_id}"
    )


# ---------------------------------------------------------
# LOAD MODEL, FAISS INDEX, CHUNKS AND GRAPH
# ---------------------------------------------------------

@lru_cache(maxsize=1)
def load_resources():
    """Load and validate the embedding model, index, chunks and graph."""

    for path in (
        INDEX_FILE,
        CHUNKS_FILE,
        GRAPH_FILE,
        CLINICAL_GRAPH_FILE,
    ):
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    print("Loading biomedical embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Loading FAISS index...")

    index = faiss.read_index(str(INDEX_FILE))

    print("Loading clinical chunks...")

    with CHUNKS_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:
        chunks = json.load(file)

    print("Loading knowledge graph...")

    with GRAPH_FILE.open("r", encoding="utf-8") as file:
          graph = json.load(file)

    print("Loading clinical relationship graph...")

    with CLINICAL_GRAPH_FILE.open("r", encoding="utf-8") as file:
          clinical_graph = json.load(file)
    if not isinstance(clinical_graph, dict):
        raise ValueError(
            "Clinical relationship graph must be a JSON object."
    )

    if not isinstance(clinical_graph.get("nodes"), list):
        raise ValueError(
             "Clinical relationship graph must contain a nodes list."
    )

    if not isinstance(clinical_graph.get("edges"), list):
        raise ValueError(
             "Clinical relationship graph must contain an edges list."
    )      

    if not isinstance(chunks, list) or not chunks:
        raise ValueError(
            "Clinical chunks must be a non-empty JSON list."
        )

    if not isinstance(graph, dict):
        raise ValueError(
            "Knowledge graph must be a JSON object."
        )

    if index.ntotal != len(chunks):
        raise ValueError(
            f"FAISS has {index.ntotal} vectors but "
            f"{len(chunks)} chunks were loaded. "
            "Use matching index and chunk files."
        )

    dimension = model.get_embedding_dimension()

    if index.d != dimension:
        raise ValueError(
            f"Embedding dimension mismatch: "
            f"index={index.d}, model={dimension}."
        )

    if index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError(
            "Expected a FAISS inner-product index. "
            "Check how the index was created."
        )

    print(
        f"Loaded {len(chunks)} chunks and "
        f"{index.ntotal} vectors."
    )

    print("Document graph:")
    print_graph_summary(graph)

    print("Clinical relationship graph:")
    print_graph_summary(clinical_graph)

    return model, index, chunks, graph, clinical_graph


def print_graph_summary(graph):
    """Print graph node and relationship counts."""

    nodes = graph.get("nodes", [])

    edges = graph.get(
        "relationships",
        graph.get("edges", [])
    )

    node_count = (
        len(nodes)
        if isinstance(nodes, list)
        else 0
    )

    edge_count = (
        len(edges)
        if isinstance(edges, list)
        else 0
    )

    print(
        f"Knowledge graph: {node_count} nodes, "
        f"{edge_count} edges"
    )


# ---------------------------------------------------------
# MEDICAL IMAGE GENERATION
# ---------------------------------------------------------

def generate_medical_images(question, answer, evidence):
    """Generate educational medical illustrations using Cloudflare."""

    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    api_token = os.getenv("CLOUDFLARE_API_TOKEN")

    if not account_id or not api_token:
        print("Cloudflare credentials are missing.")
        return []

    question_text = str(question)[:500]
    answer_text = str(answer)[:2000]

    evidence_text = "\n".join(
        str(item) for item in evidence[:3]
    )[:1000]

    image_types = [
        {
            "type": "Medical overview",
            "focus": (
                "A clear overview of the main medical topic "
                "and its important structures."
            ),
        },
        {
            "type": "Medical explanation",
            "focus": (
                "The mechanism, process, causes or progression "
                "explained in the answer."
            ),
        },
        {
            "type": "Clinical features",
            "focus": (
                "The symptoms, signs, diagnosis, prevention "
                "or treatment aspects mentioned in the answer."
            ),
        },
    ]

    generated_images = []

    url = (
        f"https://api.cloudflare.com/client/v4/accounts/"
        f"{account_id}/ai/run/"
        f"@cf/black-forest-labs/flux-1-schnell"
    )

    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
    }

    for item in image_types:

        prompt = f"""
Create a medically accurate educational illustration.

Topic: {question_text}

Answer context: {answer_text[:700]}

Image purpose: {item["focus"]}

Requirements:
- Show only information relevant to the topic and answer.
- Explain this aspect clearly through a visual illustration.
- Use correct medical anatomy and terminology.
- Use a clean white background and clear details.
- Use simple Indian English for any labels.
- Include only facts and numbers explicitly supported by the answer.
- Never invent, alter or repeat medical facts or statistics.
- Avoid unnecessary text, decorative elements and misleading visuals.
"""

        try:
            response = requests.post(
                url,
                headers=headers,
                json={"prompt": prompt},
                timeout=120,
            )

            response.raise_for_status()

            result = response.json()

            image_data = (
                result.get("result", {}).get("image")
            )

            if not image_data:
                print(
                    f"Image generation failed: {item['type']}"
                )
                continue

            image_bytes = base64.b64decode(image_data)

            filename = f"{uuid.uuid4().hex}.jpg"

            image_path = GENERATED_IMAGES_DIR / filename

            with image_path.open("wb") as image_file:
                image_file.write(image_bytes)

            generated_images.append({
                "image_url": (
                    f"{BACKEND_PUBLIC_URL}/generated-images/{filename}"
                ),
                "type": item["type"],
                "description": item["type"],
            })

            print(f"Generated image: {item['type']}")

        except Exception as error:
            print(
                f"Image generation error "
                f"({item['type']}): {error}"
            )

    return generated_images


# ---------------------------------------------------------
# KNOWLEDGE GRAPH HELPER FUNCTIONS
# ---------------------------------------------------------

def graph_node_name(node):
    """Get a readable graph node name."""

    if not isinstance(node, dict):
        return None

    value = (
        node.get("canonical_name")
        or node.get("name")
        or node.get("label")
        or node.get("id")
    )

    return (
        str(value).strip()
        if value is not None
        else None
    )


def graph_node_id(node):
    """Get the graph node ID."""

    if not isinstance(node, dict):
        return None

    value = (
        node.get("id")
        or node.get("node_id")
    )

    return (
        str(value)
        if value is not None
        else None
    )


def graph_edge_endpoints(edge):
    """Read common graph edge formats."""

    if not isinstance(edge, dict):
        return None, None

    source = (
        edge.get("source")
        or edge.get("from")
        or edge.get("subject")
        or edge.get("source_id")
    )

    target = (
        edge.get("target")
        or edge.get("to")
        or edge.get("object")
        or edge.get("target_id")
    )

    if isinstance(source, dict):
        source = (
            source.get("id")
            or source.get("name")
        )

    if isinstance(target, dict):
        target = (
            target.get("id")
            or target.get("name")
        )

    if source is None or target is None:
        return None, None

    return str(source), str(target)


def graph_edge_label(edge):
    """Get the relationship type of a graph edge."""

    if not isinstance(edge, dict):
        return "RELATED_TO"

    return str(
        edge.get("relation")
        or edge.get("type")
        or edge.get("label")
        or edge.get("predicate")
        or "RELATED_TO"
    )


def build_graph_lookup(graph):
    """Build reusable lookup structures for graph inspection."""

    raw_nodes = graph.get("nodes", [])

    raw_edges = graph.get(
        "relationships",
        graph.get("edges", [])
    )

    if not isinstance(raw_nodes, list):
        raw_nodes = []

    if not isinstance(raw_edges, list):
        raw_edges = []

    nodes_by_id = {}
    name_to_ids = {}
    adjacency = {}

    for node in raw_nodes:

        node_id = graph_node_id(node)
        name = graph_node_name(node)

        if node_id is not None:
            nodes_by_id[node_id] = node

        if name:
            lookup_id = (
                node_id
                if node_id is not None
                else name
            )

            name_to_ids.setdefault(
                normalise(name),
                set()
            ).add(lookup_id)

    for edge in raw_edges:

        source, target = graph_edge_endpoints(edge)

        if source is None or target is None:
            continue

        relation = graph_edge_label(edge)

        adjacency.setdefault(
            source,
            []
        ).append(
            (target, relation, "outgoing")
        )

        adjacency.setdefault(
            target,
            []
        ).append(
            (source, relation, "incoming")
        )

    return (
        nodes_by_id,
        name_to_ids,
        adjacency,
        raw_edges,
    )
def build_graph_visualization(
    ranked_facts,
    source_lookup=None,
    limit=MAX_GRAPH_CONTEXT,
):
    """
    Prepare graph data for the React frontend.

    Supported graph structure:
    DocumentChunk --[MENTIONS]--> MedicalConcept

    MENTIONS is an annotation relationship, not a
    clinical causal relationship.
    """

    if not isinstance(ranked_facts, list):
        ranked_facts = []

    if not isinstance(source_lookup, dict):
        source_lookup = {}

    nodes = {}
    edges = []

    for index, fact in enumerate(ranked_facts[:limit]):

        source_id = fact.get("source_chunk")
        target_id = fact.get("target_id")

        if not source_id or not target_id:
            continue

        source_id = str(source_id)
        target_id = str(target_id)

        relationship = str(
            fact.get("relationship", "")
        ).upper()

        # Only display relationships supported by this graph.
        if relationship != "MENTIONS":
            continue

        source_info = source_lookup.get(
            source_id,
            {},
        )

        # Document chunk node.
        if source_id not in nodes:

            document = source_info.get(
                "document",
                "Medical document",
            )

            chunk_id = source_info.get(
                "chunk_id",
                source_id.split("::")[-1],
            )

            nodes[source_id] = {
                "id": source_id,
                "label": f"{document} - Chunk {chunk_id}",
                "node_type": "DocumentChunk",
                "document": document,
                "source": source_info.get("source", ""),
                "chunk_id": chunk_id,
            }

        # Medical concept node.
        if target_id not in nodes:

            semantic_type = fact.get(
                "semantic_type",
                [],
            )

            nodes[target_id] = {
                "id": target_id,
                "label": fact.get(
                    "target_name",
                    "Unknown concept",
                ),
                "node_type": "MedicalConcept",
                "semantic_type": semantic_type,
            }

        # Safely convert scores.
        try:
            score = float(fact.get("score", 0.0))
        except (TypeError, ValueError):
            score = 0.0

        try:
            final_score = float(
                fact.get("final_score", 0.0)
            )
        except (TypeError, ValueError):
            final_score = 0.0

        edges.append({
            "id": f"edge_{index}",
            "source": source_id,
            "target": target_id,
            "label": "MENTIONS",
            "score": round(score, 4),
            "final_score": round(final_score, 4),
            "mention_text": fact.get(
                "mention_text",
                "",
            ),
            "mention_context": fact.get(
                "mention_context",
                "",
            ),
        })

    return {
        "nodes": list(nodes.values()),
        "edges": edges,
        "semantics": (
            "DocumentChunk-to-MedicalConcept MENTIONS "
            "relationships. These do not represent "
            "clinical causal relationships."
        ),
        "supports_clinical_multi_hop": False,
    }
# ---------------------------------------------------------
# GRAPH VISUALIZATION DATA
# ---------------------------------------------------------
def get_clinical_relationship_context(
    seed_concepts,
    clinical_graph,
    limit=MAX_GRAPH_CONTEXT
):
    """
    Retrieve evidence-backed clinical relationship candidates
    connected to concepts found in retrieved document chunks.

    Candidates are not medically validated.
    """

    nodes = clinical_graph.get("nodes", [])
    edges = clinical_graph.get("edges", [])

    if not isinstance(nodes, list) or not isinstance(edges, list):
        return []

    # Match node IDs even when one graph uses mesh:: prefixes.
    node_lookup = {}

    for node in nodes:
        if not isinstance(node, dict):
            continue

        node_id = node.get("id")

        if node_id is not None:
            node_lookup[normalize_cui(node_id)] = node

    seed_ids = {
        normalize_cui(concept.get("id"))
        for concept in seed_concepts
        if isinstance(concept, dict) and concept.get("id") is not None
    }

    results = []
    seen = set()

    for edge in edges:
        if not isinstance(edge, dict):
            continue

        # Support string IDs and endpoint objects.
        source_id, target_id = graph_edge_endpoints(edge)

        if not source_id or not target_id:
            continue

        normalized_source = normalize_cui(source_id)
        normalized_target = normalize_cui(target_id)

        # Require at least one endpoint to match a retrieved concept.
        if (
            normalized_source not in seed_ids
            and normalized_target not in seed_ids
        ):
            continue

        source_node = node_lookup.get(normalized_source)
        target_node = node_lookup.get(normalized_target)

        if not source_node or not target_node:
            continue

        relation = graph_edge_label(edge)

        edge_key = (
            normalized_source,
            relation,
            normalized_target
        )

        if edge_key in seen:
            continue

        seen.add(edge_key)

        # Accept common evidence formats.
        evidence_items = edge.get("evidence", [])

        if isinstance(evidence_items, dict):
            evidence_items = [evidence_items]

        elif isinstance(evidence_items, str):
            evidence_items = [{"sentence": evidence_items}]

        elif not isinstance(evidence_items, list):
            evidence_items = []

        # Also support evidence stored directly on the edge.
        if not evidence_items:
            direct_evidence = (
                edge.get("evidence_sentence")
                or edge.get("evidence_text")
            )

            if direct_evidence:
                evidence_items = [{
                    "sentence": direct_evidence,
                    "phrase": edge.get("evidence_phrase", ""),
                    "chunk_id": edge.get("evidence_chunk_id"),
                    "source_path": edge.get("source_path", "")
                }]

        for evidence_item in evidence_items:
            if isinstance(evidence_item, str):
                evidence_item = {"sentence": evidence_item}

            if not isinstance(evidence_item, dict):
                continue

            sentence = (
                evidence_item.get("sentence")
                or evidence_item.get("evidence_sentence")
                or evidence_item.get("text")
                or ""
            )

            # Do not display a candidate without supporting evidence.
            if not str(sentence).strip():
                continue

            results.append({
                "source_id": source_id,
                "source_name": graph_node_name(source_node) or source_id,
                "target_id": target_id,
                "target_name": graph_node_name(target_node) or target_id,
                "relationship": relation,
                "evidence_sentence": str(sentence),
                "evidence_phrase": evidence_item.get(
                    "phrase",
                    evidence_item.get("evidence_phrase", "")
                ),
                "evidence_chunk_id": evidence_item.get(
                    "chunk_id",
                    evidence_item.get("evidence_chunk_id")
                ),
                "source_path": (
                    evidence_item.get("source_path")
                    or evidence_item.get("document")
                    or evidence_item.get("source")
                    or ""
                ),
                "source_linking_score": evidence_item.get(
                    "source_linking_score"
                ),
                "target_linking_score": evidence_item.get(
                    "target_linking_score"
                ),
                "candidate_status": "requires_medical_validation",
                "relationship_confidence": None
            })

    return results[:max(0, limit)]
def rank_clinical_relationships_for_question(
    question,
    relationships,
    model,
    limit=10
):
    """Rank clinical relationship candidates by question relevance."""

    import numpy as np

    if not relationships:
        return []

    texts = []

    for item in relationships:
        relationship_text = (
            f"{item.get('source_name', '')} "
            f"{item.get('relationship', '')} "
            f"{item.get('target_name', '')}. "
            f"{item.get('evidence_sentence', '')}"
        )
        texts.append(relationship_text)

    embeddings = model.encode(
        [question] + texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    question_embedding = embeddings[0]
    relationship_embeddings = embeddings[1:]

    scores = np.dot(
        relationship_embeddings,
        question_embedding
    )

    ranked = []

    for relationship, score in zip(relationships, scores):

        ranked.append({
            **relationship,
            "relevance_score": float(score)
        })

    ranked.sort(
        key=lambda item: item["relevance_score"],
        reverse=True
    )

    return ranked[:max(0, limit)]

# ---------------------------------------------------------
# CORRECTED CHUNK-TO-GRAPH CONCEPT LOOKUP
# ---------------------------------------------------------

def get_chunk_graph_concepts(
    chunk,
    graph,
    limit=MAX_GRAPH_CONTEXT,
):
    """
    Return unique, directly linked MENTIONS concepts.

    Correct chunk ID format:
    chunk::{source}::{document_path}::{chunk_id}

    Duplicate edges are removed.
    Weak links are filtered.
    """

    if not isinstance(chunk, dict):
        return []

    chunk_node_id = build_chunk_node_id(chunk)

    if chunk_node_id is None:
        return []

    nodes = graph.get("nodes", [])

    edges = graph.get(
        "relationships",
        graph.get("edges", [])
    )

    if (
        not isinstance(nodes, list)
        or not isinstance(edges, list)
    ):
        return []

    node_lookup = {}

    for node in nodes:

        if not isinstance(node, dict):
            continue

        node_id = graph_node_id(node)

        if node_id is not None:
            node_lookup[node_id] = node

    unique = {}

    for edge in edges:

        if not isinstance(edge, dict):
            continue

        source, target = graph_edge_endpoints(edge)

        # Match the complete graph chunk ID.
        if source != chunk_node_id:
            continue

        # Only use direct MENTIONS relationships.
        if graph_edge_label(edge).upper() != "MENTIONS":
            continue

        node = node_lookup.get(target)

        if not node:
            continue

        name = graph_node_name(node)

        if not name:
            continue

        try:
            score = float(
                edge.get("score", 0.0)
            )
        except (TypeError, ValueError):
            score = 0.0

        if score < MIN_GRAPH_SCORE:
            continue

        key = (
            target,
            normalise(name)
        )

        concept = {
            "id": target,
            "name": name,
            "semantic_type": node.get(
                "semantic_type",
                []
            ),
            "relationship": "MENTIONS",
            "score": score,
            "mention_text": edge.get("mention_text", ""),
            "start_char": edge.get("start_char"),
            "end_char": edge.get("end_char"),
        }

        # Keep the highest-scoring duplicate edge.
        if (
            key not in unique
            or score > unique[key]["score"]
        ):
            unique[key] = concept

    results = sorted(
        unique.values(),
        key=lambda item: item["score"],
        reverse=True,
    )

    return results[:max(0, limit)]



def related_graph_context(
    chunk,
    graph,
    hops=GRAPH_HOPS,
):
    """
    Return direct chunk-to-concept links with
    surrounding mention context.

    The hops argument is retained for compatibility.
    """

    if not isinstance(chunk, dict):
        return []

    chunk_node_id = build_chunk_node_id(chunk)

    if chunk_node_id is None:
        return []

    concepts = get_chunk_graph_concepts(
        chunk=chunk,
        graph=graph,
        limit=MAX_GRAPH_CONTEXT,
    )

    chunk_text = chunk.get("text", "")

    results = []

    for concept in concepts:

        mention_context = extract_mention_context(
            text=chunk_text,
            start_char=concept.get("start_char"),
            end_char=concept.get("end_char"),
        )

        results.append({
            "source_chunk": chunk_node_id,
            "target_id": concept["id"],
            "target_name": concept["name"],
            "relationship": concept["relationship"],
            "score": concept["score"],
            "semantic_type": concept["semantic_type"],
            "mention_text": concept.get(
                "mention_text",
                "",
            ),
            "mention_context": mention_context,
            "start_char": concept.get("start_char"),
            "end_char": concept.get("end_char"),
        })

    return results

def extract_mention_context(
    text,
    start_char,
    end_char,
    window=120,
):
    """Extract text surrounding a graph mention."""

    if not isinstance(text, str):
        return ""

    try:
        start_char = int(start_char)
        end_char = int(end_char)
    except (TypeError, ValueError):
        return ""

    if start_char < 0 or end_char <= start_char:
        return ""

    if end_char > len(text):
        return ""

    context_start = max(0, start_char - window)
    context_end = min(len(text), end_char + window)

    return text[context_start:context_end].replace("\n", " ")




def rank_graph_facts_for_question(
    question,
    graph_facts,
    model,
    limit=10,
):
    """
    Rank biomedical graph facts based on question relevance.

    Combines:
    1. Medical concept similarity
    2. Mention similarity
    3. Clinical context similarity
    4. Original graph confidence
    5. Clinical relevance

    Also reduces generic concepts and removes duplicate concepts.
    """

    import re
    import numpy as np

    # --------------------------------------------------
    # 1. Validate inputs
    # --------------------------------------------------

    if not isinstance(question, str) or not question.strip():
        return []

    if not graph_facts or limit <= 0:
        return []

    # --------------------------------------------------
    # 2. Generic concepts
    # --------------------------------------------------

    generic_concepts = {
        "patient",
        "patients",
        "risk",
        "indicator",
        "indicators",
        "health care",
        "disease",
        "diseases",
        "symptom",
        "symptoms",
        "sign",
        "signs",
        "outpatient",
        "outpatients",
    }

    # --------------------------------------------------
    # 3. Clinical warning-sign vocabulary
    # --------------------------------------------------

    dengue_warning_terms = {
        "abdominal pain",
        "abdominal tenderness",
        "persistent vomiting",
        "fluid accumulation",
        "ascites",
        "pleural effusion",
        "mucosal bleeding",
        "gum bleeding",
        "bleeding gums",
        "nose bleeding",
        "epistaxis",
        "lethargy",
        "restlessness",
        "hepatomegaly",
        "liver enlargement",
        "hematocrit",
        "haematocrit",
        "packed red-cell volume",
        "packed cell volume",
        "platelet count",
    }

    question_lower = question.lower()

    dengue_warning_query = (
        "dengue" in question_lower
        and any(
            term in question_lower
            for term in (
                "warning sign",
                "severe",
                "complication",
            )
        )
    )

    # --------------------------------------------------
    # 4. Prepare graph facts
    # --------------------------------------------------

    prepared_facts = []

    for fact in graph_facts:

        concept = str(
            fact.get("target_name") or ""
        ).strip()

        mention = str(
            fact.get("mention_text") or ""
        ).strip()

        context = str(
            fact.get("mention_context") or ""
        ).strip()

        if not concept and not mention and not context:
            continue

        prepared_facts.append({
            **fact,
            "target_name": concept,
            "mention_text": mention,
            "mention_context": context,
        })

    if not prepared_facts:
        return []

    # --------------------------------------------------
    # 5. Prepare texts for embedding
    # --------------------------------------------------

    concept_texts = [
        fact["target_name"] or fact["mention_text"]
        for fact in prepared_facts
    ]

    mention_texts = [
        fact["mention_text"] or fact["target_name"]
        for fact in prepared_facts
    ]

    context_texts = [
        fact["mention_context"][:1200]
        or fact["target_name"]
        or fact["mention_text"]
        for fact in prepared_facts
    ]

    all_texts = (
        [question]
        + concept_texts
        + mention_texts
        + context_texts
    )

    # --------------------------------------------------
    # 6. Generate embeddings
    # --------------------------------------------------

    embeddings = model.encode(
        all_texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    embeddings = np.asarray(embeddings)

    count = len(prepared_facts)

    question_embedding = embeddings[0]

    concept_embeddings = embeddings[
        1:1 + count
    ]

    mention_embeddings = embeddings[
        1 + count:1 + 2 * count
    ]

    context_embeddings = embeddings[
        1 + 2 * count:1 + 3 * count
    ]

    # --------------------------------------------------
    # 7. Calculate semantic similarities
    # --------------------------------------------------

    concept_scores = np.dot(
        concept_embeddings,
        question_embedding,
    )

    mention_scores = np.dot(
        mention_embeddings,
        question_embedding,
    )

    context_scores = np.dot(
        context_embeddings,
        question_embedding,
    )

    ranked_facts = []

    # --------------------------------------------------
    # 8. Calculate ranking scores
    # --------------------------------------------------

    for fact, concept_score, mention_score, context_score in zip(
        prepared_facts,
        concept_scores,
        mention_scores,
        context_scores,
    ):

        concept = fact["target_name"]
        mention = fact["mention_text"]
        context = fact["mention_context"]

        concept_lower = concept.lower()
        mention_lower = mention.lower()
        context_lower = context.lower()

        # ----------------------------------------------
        # A. Semantic relevance
        # ----------------------------------------------

        concept_score = float(concept_score)
        mention_score = float(mention_score)
        context_score = float(context_score)

        semantic_score = (
            0.45 * concept_score
            + 0.20 * mention_score
            + 0.35 * context_score
        )

        # ----------------------------------------------
        # B. Original graph confidence
        # ----------------------------------------------

        try:
            graph_score = float(
                fact.get("score", 0.0)
            )

            if not np.isfinite(graph_score):
                graph_score = 0.0

        except (TypeError, ValueError):
            graph_score = 0.0

        graph_score = max(
            0.0,
            min(1.0, graph_score),
        )

        # ----------------------------------------------
        # C. Generic concept penalty
        # ----------------------------------------------

        normalized_concept = re.sub(
            r"\s+",
            " ",
            concept_lower,
        ).strip()

        generic_penalty = (
            0.12
            if normalized_concept in generic_concepts
            else 0.0
        )

        # ----------------------------------------------
        # D. Clinical relevance
        # ----------------------------------------------

        clinical_score = 0.0

        if dengue_warning_query:

            searchable_text = (
                concept_lower + " " + mention_lower
            )

            if any(
                term in searchable_text
                for term in dengue_warning_terms
            ):
                clinical_score += 0.70

            if (
                "warning sign" in context_lower
                or "warning signs" in context_lower
            ):
                clinical_score += 0.30

        clinical_score = min(
            1.0,
            clinical_score,
        )

        # ----------------------------------------------
        # E. Final ranking score
        # ----------------------------------------------

        final_score = (
            0.75 * semantic_score
            + 0.15 * graph_score
            + 0.10 * clinical_score
            - generic_penalty
        )

        # ----------------------------------------------
        # F. Store scores
        # ----------------------------------------------

        ranked_facts.append({
            **fact,

            "concept_score": concept_score,
            "mention_score": mention_score,
            "context_score": context_score,

            "semantic_score": semantic_score,
            "relevance_score": semantic_score,

            "graph_score": graph_score,
            "clinical_score": clinical_score,
            "generic_penalty": generic_penalty,

            "final_score": final_score,
        })

    # --------------------------------------------------
    # 9. Sort by final score
    # --------------------------------------------------

    ranked_facts.sort(
        key=lambda item: item["final_score"],
        reverse=True,
    )

    # --------------------------------------------------
    # 10. Remove duplicate concepts
    # --------------------------------------------------

    unique_facts = []

    seen_concepts = set()

    for fact in ranked_facts:

        concept = re.sub(
            r"[^a-z0-9]+",
            " ",
            fact.get("target_name", "").lower(),
        ).strip()

        # Use mention text if target concept is missing
        if not concept:

            concept = re.sub(
                r"[^a-z0-9]+",
                " ",
                fact.get("mention_text", "").lower(),
            ).strip()

        if not concept:
            continue

        if concept in seen_concepts:
            continue

        seen_concepts.add(concept)

        unique_facts.append(fact)

    # --------------------------------------------------
    # 11. Return top-ranked unique concepts
    # --------------------------------------------------

    return unique_facts[:max(0, limit)]


def is_indian_government_source(chunk):

    document = normalise(
        chunk.get("document", "")
    )

    source = normalise(
        chunk.get("source", "")
    )

    title = normalise(
        chunk.get("title", "")
    )

    text = normalise(
        chunk.get("text", "")
    )

    official_source = any(
        term in value
        for value in (
            source,
            document,
            title,
        )
        for term in (
            "india govt",
            "ncvbdc",
            "dengue situation in india",
            "national center for vector borne diseases control",
            "national centre for vector borne diseases control",
        )
    )

    table_content = (
        "affected states" in text
        or "cases and deaths in the country" in text
    )

    return official_source or (
        table_content
        and (
            "2025" in text
            or "2026" in text
        )
    )


def is_state_statistics_chunk(
    chunk,
    requested_state=None,
):

    text = normalise(
        chunk.get("text", "")
    )

    if requested_state:

        if normalise(requested_state) not in text:
            return False

    has_table_heading = (
        "affected states" in text
        or "cases and deaths in the country" in text
    )

    has_years = sum(
        year in text
        for year in (
            "2021",
            "2022",
            "2023",
            "2024",
            "2025",
            "2026",
        )
    ) >= 2

    return has_table_heading or has_years


def extract_requested_state(question):

    q = normalise(question)

    for state in INDIAN_STATES:

        if normalise(state) in q:
            return state

    return None


# ---------------------------------------------------------
# SEMANTIC RETRIEVAL USING FAISS
# ---------------------------------------------------------

def retrieve_candidates(
    question,
    model,
    index,
    chunks,
):
    """Run semantic retrieval using the existing FAISS index."""

    query_vector = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    if query_vector.shape[1] != index.d:
        raise ValueError(
            "Query embedding dimension does not match FAISS index."
        )

    count = min(
        CANDIDATE_COUNT,
        index.ntotal
    )

    similarities, indices = index.search(
        query_vector,
        count,
    )

    results = []
    seen = set()

    for similarity, idx in zip(
        similarities[0],
        indices[0],
    ):

        idx = int(idx)

        if (
            idx < 0
            or idx >= len(chunks)
            or idx in seen
        ):
            continue

        seen.add(idx)

        chunk = chunks[idx]

        if (
            not isinstance(chunk, dict)
            or not chunk.get("text")
        ):
            continue

        results.append({
            "index": idx,
            "similarity": float(similarity),
            "priority": 0.0,
        })

    return results

# ---------------------------------------------------------
# INDIAN DENGUE STATISTICS QUESTION DETECTION
# ---------------------------------------------------------

def is_indian_statistics_question(question):

    q = normalise(question)

    india_match = any(
        normalise(term) in q
        for term in INDIA_TERMS
    )

    stats_match = any(
        normalise(term) in q
        for term in STATISTICS_TERMS
    )

    return india_match and stats_match
# ---------------------------------------------------------
# EVIDENCE SELECTION AND RANKING
# ---------------------------------------------------------

def select_evidence(
    question,
    candidates,
    chunks,
):
    """
    Rank semantic candidates and add matching official
    government table chunks for Indian statistics questions.
    """

    stats_question = is_indian_statistics_question(
        question
    )

    requested_state = extract_requested_state(
        question
    )

    by_index = {
        item["index"]: dict(item)
        for item in candidates
    }

    if stats_question:

        for idx, chunk in enumerate(chunks):

            if (
                not isinstance(chunk, dict)
                or not chunk.get("text")
            ):
                continue

            official = is_indian_government_source(
                chunk
            )

            table_match = is_state_statistics_chunk(
                chunk,
                requested_state=requested_state,
            )

            if official and table_match:

                by_index.setdefault(
                    idx,
                    {
                        "index": idx,
                        "similarity": 0.0,
                        "priority": 0.0,
                        "injected_by_rule": True,
                    },
                )

    ranked = list(
        by_index.values()
    )

    for item in ranked:

        chunk = chunks[item["index"]]

        item.setdefault(
            "injected_by_rule",
            False
        )

        if stats_question:

            if is_indian_government_source(chunk):

                item["priority"] = 2.0

            elif is_state_statistics_chunk(
                chunk,
                requested_state,
            ):

                item["priority"] = 1.0

        item["rank_score"] = (
            item["similarity"]
            + item.get("priority", 0.0)
        )

    ranked.sort(
        key=lambda item: item["rank_score"],
        reverse=True,
    )

    selected = ranked[:FINAL_SOURCE_COUNT]

    if stats_question:

        official_items = [
            item
            for item in ranked
            if is_indian_government_source(
                chunks[item["index"]]
            )
            and is_state_statistics_chunk(
                chunks[item["index"]],
                requested_state=requested_state,
            )
        ]

        if (
            official_items
            and not any(
                is_indian_government_source(
                    chunks[item["index"]]
                )
                for item in selected
            )
        ):

            if selected:
                selected[-1] = official_items[0]

            else:
                selected = [
                    official_items[0]
                ]

    deduplicated = []
    seen_indices = set()

    for item in selected:

        if item["index"] not in seen_indices:

            deduplicated.append(item)

            seen_indices.add(
                item["index"]
            )

    return deduplicated


# ---------------------------------------------------------
# MAIN QUESTION-ANSWERING FUNCTION
# ---------------------------------------------------------


def answer_question(question: str) -> dict:
    """
    Answer a question using retrieved evidence,
    knowledge graph annotations, and question-aware
    graph fact ranking.
    """

    question = question.strip()

    if not question:
        raise ValueError(
            "Please enter a question."
        )

    model, index, chunks, graph, clinical_graph = load_resources()

    # --------------------------------------------------
    # Step 1: Retrieve semantic candidates
    # --------------------------------------------------

    candidates = retrieve_candidates(
        question,
        model,
        index,
        chunks,
    )

    # --------------------------------------------------
    # Step 2: Select relevant evidence
    # --------------------------------------------------

    ranked = select_evidence(
        question,
        candidates,
        chunks,
    )

    if not ranked:
        raise ValueError(
            "No valid medical passages were retrieved."
        )

    evidence = []
    sources = []

    all_graph_relationships = []
    all_concepts = {}

    # --------------------------------------------------
    # Step 3: Collect evidence and graph relationships
    # --------------------------------------------------

    for item in ranked:

        chunk = chunks[item["index"]]

        document = str(
            chunk.get(
                "document",
                "Unknown document",
            )
        )

        source = str(
            chunk.get(
                "source",
                document,
            )
        )

        chunk_id = chunk.get(
            "chunk_id",
            item["index"],
        )

        chunk_text = str(
            chunk["text"]
        )

        graph_facts = related_graph_context(
            chunk,
            graph,
        )

        for fact in graph_facts:

            all_graph_relationships.append(
                fact
            )

            concept_key = (
                fact["target_id"],
                normalise(fact["target_name"]),
            )

            existing = all_concepts.get(
                concept_key
            )

            if (
                existing is None
                or fact["score"] > existing["score"]
            ):

                all_concepts[concept_key] = {
                    "id": fact["target_id"],
                    "name": fact["target_name"],
                    "semantic_type": fact["semantic_type"],
                    "source": source,
                    "score": fact["score"],
                }

        evidence.append(
            f"[Document: {document}; "
            f"Source: {source}; Chunk: {chunk_id}]\n"
            f"{chunk_text}"
        )

        sources.append({
            "graph_node_id": build_chunk_node_id(chunk),
            "title": str(
                chunk.get(
                    "title",
                    document,
                )
            ),
            "document": document,
            "source": source,
            "chunk_id": chunk_id,
            "score": round(
                item["similarity"],
                4,
            ),
            "selected_by_rule": bool(
                item.get(
                    "injected_by_rule",
                    False,
                )
            ),
            "text": chunk_text,
            "graph_relationships": [
                (
                    f"{fact['source_chunk']} "
                    f"--[{fact['relationship']}]--> "
                    f"{fact['target_name']}"
                )
                for fact in graph_facts
            ],
        })

    # --------------------------------------------------
    # Step 4: Rank graph facts for the current question
    # --------------------------------------------------

    ranked_graph_facts = rank_graph_facts_for_question(
        question=question,
        graph_facts=all_graph_relationships,
        model=model,
        limit=MAX_GRAPH_CONTEXT,
    )
    # --------------------------------------------------
# Step 4B: Retrieve clinical relationship candidates
# --------------------------------------------------
    # --------------------------------------------------
    # Step 4B: Retrieve and rank clinical relationships
    # --------------------------------------------------

    seed_concepts = list(all_concepts.values())
    print("\n========== CLINICAL GRAPH DEBUG ==========")

    print("Seed concepts:", len(seed_concepts))
    print("Seed concept samples:", seed_concepts[:5])

    print("Clinical graph nodes:", len(clinical_graph.get("nodes", [])))
    print("Clinical graph edges:", len(clinical_graph.get("edges", [])))

    print("Clinical node samples:", clinical_graph.get("nodes", [])[:2])
    print("Clinical edge samples:", clinical_graph.get("edges", [])[:2])

    print("==========================================")
    clinical_relationships = get_clinical_relationship_context(
        seed_concepts=seed_concepts,
        clinical_graph=clinical_graph,
        limit=MAX_GRAPH_CONTEXT * 3
    )

    ranked_clinical_relationships = (
        rank_clinical_relationships_for_question(
            question=question,
            relationships=clinical_relationships,
            model=model,
            limit=MAX_GRAPH_CONTEXT
        )
    )

    print("\nClinical graph diagnostics:")
    print("Retrieved seed concepts:", len(seed_concepts))
    print("Matched clinical candidates:", len(clinical_relationships))
    print("Ranked clinical candidates:", len(ranked_clinical_relationships))

    # --------------------------------------------------
    # Prepare interactive graph visualization data
    # --------------------------------------------------

    source_lookup = {
        source["graph_node_id"]: source
        for source in sources
        if source.get("graph_node_id")
    }

    graph_visualization = build_graph_visualization(
        ranked_facts=ranked_graph_facts,
        source_lookup=source_lookup,
        limit=MAX_GRAPH_CONTEXT,
    )

    # Add concept-to-concept clinical relationship candidates.

    clinical_node_lookup = {
        str(node.get("id")): node
        for node in clinical_graph.get("nodes", [])
        if isinstance(node, dict) and node.get("id") is not None
    }

    visual_nodes = {
        node["id"]: node
        for node in graph_visualization["nodes"]
    }

    for fact in ranked_clinical_relationships:

        source_id = fact["source_id"]
        target_id = fact["target_id"]

        source_node = clinical_node_lookup.get(source_id, {})
        target_node = clinical_node_lookup.get(target_id, {})

        if source_id not in visual_nodes:
            visual_nodes[source_id] = {
                "id": source_id,
                "label": fact["source_name"],
                "node_type": "MedicalConcept",
                "ontology_class": source_node.get(
                    "ontology_class",
                    "Unknown"
                )
            }

        if target_id not in visual_nodes:
            visual_nodes[target_id] = {
                "id": target_id,
                "label": fact["target_name"],
                "node_type": "MedicalConcept",
                "ontology_class": target_node.get(
                    "ontology_class",
                    "Unknown"
                )
            }

        graph_visualization["edges"].append({
            "id": (
                f"clinical_{source_id}_"
                f"{fact['relationship']}_{target_id}"
            ),
            "source": source_id,
            "target": target_id,
            "label": fact["relationship"],
            "relationship_type": fact["relationship"],
            "candidate_status": "requires_medical_validation",
            "evidence": fact["evidence_sentence"],
            "relevance_score": round(
                fact["relevance_score"], 4
            )
        })

    graph_visualization["nodes"] = list(visual_nodes.values())

    graph_visualization["semantics"] = (
        "Contains document-to-concept MENTIONS edges and "
        "evidence-backed but unvalidated concept-to-concept "
        "relationship candidates."
    )

    graph_visualization["supports_clinical_relationship_retrieval"] = True
    graph_visualization["supports_clinical_multi_hop"] = False
    # --------------------------------------------------
    # Step 5: Prepare question-specific instructions
    # --------------------------------------------------

    stats_question = is_indian_statistics_question(
        question
    )

    statistics_instructions = ""

    if stats_question:

        statistics_instructions = """
- This question concerns Indian dengue statistics.
- Prefer the Indian government state-wise table if present.
- Extract requested values directly from the supplied table.
- Keep case counts and death counts separate.
- Preserve the correct year labels.
- Do not use figures from other countries.
- Do not invent missing numbers or calculate totals from
  incomplete data.
- If 2026 has an asterisk, explain that its reporting period
  or footnote needs verification before treating it as a
  complete annual total.
- If the required government table is absent, say so clearly.
"""

    graph_instructions = """
- MENTIONS edges connect document chunks to medical concepts.
- MENTIONS edges do not establish clinical causation.
- Use graph facts only as supporting context.
- Prioritize the original retrieved passage text for clinical answers.
- Do not invent medical facts or relationships.
- Do not generate a separate list of clinical relationship candidates
  in the answer.
"""

    # --------------------------------------------------
    # Step 6: Format ranked graph facts
    # --------------------------------------------------

    ranked_graph_lines = []

    for rank_number, fact in enumerate(
        ranked_graph_facts,
        start=1,
    ):

        concept = fact.get(
            "target_name",
            "Unknown concept",
        )

        mention = fact.get(
            "mention_text",
            "",
        )

        relationship = fact.get(
            "relationship",
            "RELATED_TO",
        )

        source_chunk = fact.get(
            "source_chunk",
            "Unknown chunk",
        )

        context = fact.get(
            "mention_context",
            "",
        )

        final_score = fact.get(
            "final_score",
            0.0,
        )

        ranked_graph_lines.append(
            f"""
Rank: {rank_number}
Concept: {concept}
Mention: {mention}
Relationship: {relationship}
Source chunk: {source_chunk}
Final relevance score: {final_score:.3f}
Clinical context: {context[:1200]}
"""
        )

    graph_text = (
        "\n".join(ranked_graph_lines)
        if ranked_graph_lines
        else "No relevant graph facts were found."
    )
    # Format clinical relationship candidates for the LLM.

    clinical_graph_lines = []

    for rank_number, fact in enumerate(
       ranked_clinical_relationships,
       start=1
    ):
        clinical_graph_lines.append(
            f"""
    Candidate {rank_number}
    Source concept: {fact['source_name']}
    Relationship: {fact['relationship']}
    Target concept: {fact['target_name']}
    Evidence sentence: {fact['evidence_sentence']}
    Evidence phrase: {fact['evidence_phrase']}
    Evidence document: {fact['source_path']}
    Evidence chunk: {fact['evidence_chunk_id']}
    Status: REQUIRES MEDICAL VALIDATION
    Question relevance score: {fact['relevance_score']:.3f}
    """
    )

    clinical_graph_text = (
       "\n".join(clinical_graph_lines)
       if clinical_graph_lines
       else "No relevant clinical relationship candidates found."
    )
    # --------------------------------------------------
    # Step 7: Build the LLM prompt
    # --------------------------------------------------

    evidence_text = "\n".join(evidence)

    prompt = f"""
You are a medical information assistant using retrieved documents.

Answer the user's question using the evidence below.
Do not invent medical facts, statistics, dates, or sources.

General instructions:
- Answer directly in simple English.
- Prefer passages that directly support the answer.
- If evidence is insufficient, explain what is missing.
- Similarity scores are ranking signals, not proof of correctness.
- Symptoms alone cannot confirm a diagnosis.
- For urgent medical warning signs, advise prompt professional care.
- Distinguish source-supported facts from uncertainty.
- Do not claim a document is current unless its date supports that.
- Do not treat graph annotations as clinical evidence by themselves.

{statistics_instructions}

Knowledge graph instructions:
{graph_instructions}

Question:
{question}

Retrieved document passages:
{evidence_text}

Question-aware ranked graph facts:
{graph_text}



Give a concise, structured answer grounded in the retrieved evidence.
"""

    # --------------------------------------------------
    # Step 8: Generate answer using Ollama
    # --------------------------------------------------

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
    )

    answer_text = response["message"]["content"]

    # --------------------------------------------------
    # Step 9: Generate supporting medical images
    # --------------------------------------------------

    images = generate_medical_images(
        question=question,
        answer=answer_text,
        evidence=evidence,
    )

    # --------------------------------------------------
    # Step 10: Prepare unique graph concepts
    # --------------------------------------------------

    concepts = sorted(
        all_concepts.values(),
        key=lambda item: item["score"],
        reverse=True,
    )[:MAX_GRAPH_CONTEXT]

    # --------------------------------------------------
    # Step 11: Format original graph relationships
    # --------------------------------------------------

    formatted_relationships = list(
        dict.fromkeys(
            (
                f"{fact['source_chunk']} "
                f"--[{fact['relationship']}]--> "
                f"{fact['target_name']}"
            )
            for fact in all_graph_relationships
        )
    )

        # --------------------------------------------------
    # Step 12: Prepare ranked graph facts for API response
    # --------------------------------------------------

    formatted_ranked_facts = []

    for fact in ranked_graph_facts:

        try:
            semantic_score = float(
                fact.get("semantic_score", 0.0)
            )
        except (TypeError, ValueError):
            semantic_score = 0.0

        try:
            graph_score = float(
                fact.get("graph_score", 0.0)
            )
        except (TypeError, ValueError):
            graph_score = 0.0

        try:
            clinical_score = float(
                fact.get("clinical_score", 0.0)
            )
        except (TypeError, ValueError):
            clinical_score = 0.0

        try:
            final_score = float(
                fact.get("final_score", 0.0)
            )
        except (TypeError, ValueError):
            final_score = 0.0

        formatted_ranked_facts.append({
            "concept": fact.get(
                "target_name",
                "",
            ),
            "mention": fact.get(
                "mention_text",
                "",
            ),
            "relationship": fact.get(
                "relationship",
                "",
            ),
            "source_chunk": fact.get(
                "source_chunk",
                "",
            ),
            "semantic_score": round(
                semantic_score,
                4,
            ),
            "graph_score": round(
                graph_score,
                4,
            ),
            "clinical_score": round(
                clinical_score,
                4,
            ),
            "final_score": round(
                final_score,
                4,
            ),
            "context": fact.get(
                "mention_context",
                "",
            ),
        })

    # --------------------------------------------------
    # Step 13: Return API response
    # --------------------------------------------------

    return {
        "answer": answer_text,
        "images": images,
        "sources": sources,
        "concepts": concepts,
        "graph_relationships": formatted_relationships[
            :MAX_GRAPH_CONTEXT
        ],
        "clinical_relationships": [
           {
              "source": fact["source_name"],
              "source_id": fact["source_id"],
              "relationship": fact["relationship"],
              "target": fact["target_name"],
              "target_id": fact["target_id"],
              "evidence": fact["evidence_sentence"],
              "evidence_phrase": fact["evidence_phrase"],
              "evidence_document": fact["source_path"],
              "evidence_chunk_id": fact["evidence_chunk_id"],
              "candidate_status": fact["candidate_status"],
              "relevance_score": round(
              fact["relevance_score"], 4
               )
            }
            for fact in ranked_clinical_relationships
        ],
        "clinical_relationship_count": len(
           ranked_clinical_relationships
        ),
        "clinical_relationships_validated": False,
        "ranked_graph_facts": formatted_ranked_facts,
        "model": OLLAMA_MODEL,
        "retrieved_count": len(sources),
        "graph_facts_count": len(all_graph_relationships),
        "ranked_graph_facts_count": len(ranked_graph_facts),
        "warning": (
            "For educational information only. This response "
            "is not a medical diagnosis or a substitute for "
            "professional care."
        ),
        "graph_visualization": graph_visualization,

        "graph_node_count": len(
            graph_visualization["nodes"]
         ),

        "graph_edge_count": len(
             graph_visualization["edges"]
         ),

        "graph_relationship_semantics": (
           "DocumentChunk-to-MedicalConcept MENTIONS edges and "
           "unvalidated MedicalConcept-to-MedicalConcept "
           "relationship candidates."
        ),

        "clinical_multi_hop_supported": False,
}
