
import json
import uuid
from pathlib import Path
from typing import Any
from fastapi.responses import FileResponse
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.qa_service import (
    answer_question,
    load_resources,
    generate_medical_images,
)

ROOT = Path(__file__).resolve().parent.parent
ENTITIES_FILE = ROOT / "ontology_entities.json"
GRAPH_FILE = ROOT / "medical_knowledge_graph.json"

app = FastAPI(title="Medical Graph RAG API")
# ---------------------------------------------------------
# BACKGROUND MEDICAL IMAGE JOBS
# ---------------------------------------------------------

IMAGE_JOBS = {}


def run_image_generation(job_id, question, answer, evidence):
    IMAGE_JOBS[job_id]["status"] = "processing"

    try:
        images = generate_medical_images(
            question,
            answer,
            evidence,
        )

        IMAGE_JOBS[job_id]["images"] = images
        IMAGE_JOBS[job_id]["status"] = "completed"

    except Exception as exc:
        print(f"Background image generation failed: {exc}")

        IMAGE_JOBS[job_id]["images"] = []
        IMAGE_JOBS[job_id]["status"] = "failed"
GENERATED_IMAGES_DIR = ROOT / "static" / "generated_images"
GENERATED_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

@app.get("/generated-images/{filename}")
def get_generated_image(filename: str):
    image_path = GENERATED_IMAGES_DIR / filename

    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="Image not found")

    return FileResponse(image_path)
@app.get("/api/images/{job_id}")
def get_image_job(job_id: str):
    print("IMAGE JOB REQUESTED:", job_id)
    print("AVAILABLE IMAGE JOBS:", list(IMAGE_JOBS.keys()))
    job = IMAGE_JOBS.get(job_id)

    if job is None:
        raise HTTPException(
            status_code=404,
            detail="Image job not found",
        )


    return job
@app.get("/debug-generated-images")
def debug_generated_images():
    return {
        "directory": str(GENERATED_IMAGES_DIR),
        "directory_exists": GENERATED_IMAGES_DIR.exists(),
        "files": [file.name for file in GENERATED_IMAGES_DIR.glob("*")]
    }
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
class GraphReasoningRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    max_hops: int = Field(default=3, ge=1, le=4)
    max_paths: int = Field(default=100, ge=1, le=500)
def read_json(path: Path) -> Any:
    try:
        return (
            json.loads(path.read_text(encoding="utf-8"))
            if path.exists()
            else None
        )
    except (OSError, json.JSONDecodeError):
        return None


def list_from(data):
    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        for key in ("entities", "nodes", "data", "results"):
            if isinstance(data.get(key), list):
                return data[key]

    return []


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "entities_file_found": ENTITIES_FILE.exists(),
        "graph_file_found": GRAPH_FILE.exists(),
        "qa_adapter": "configured",
    }


@app.get("/api/stats")
def stats():
    try:
        model, index, chunks, graph = load_resources()

        entities_data = list_from(read_json(ENTITIES_FILE))

        graph_nodes = graph.get("nodes", [])
        graph_relationships = graph.get(
            "relationships",
            graph.get("edges", [])
        )

        return {
            "metrics": [
                {
                    "label": "Source chunks",
                    "value": str(len(chunks)),
                    "note": "Loaded clinical document chunks"
                },
                {
                    "label": "FAISS vectors",
                    "value": str(index.ntotal),
                    "note": "Loaded embedding vectors"
                },
                {
                    "label": "Graph nodes",
                    "value": str(len(graph_nodes)),
                    "note": "Document knowledge graph"
                },
                {
                    "label": "Graph relationships",
                    "value": str(len(graph_relationships)),
                    "note": "Document graph relationships"
                },
                {
                    "label": "Unique entities",
                    "value": str(len(entities_data)),
                    "note": "Loaded ontology entity list"
                }
            ]
        }

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Unable to load project statistics: {exc}"
        ) from exc

@app.get("/api/relationships")
def relationships(limit: int = 100, q: str = ""):
    try:
        graph = read_json(GRAPH_FILE) or {}

        nodes = graph.get("nodes", [])
        edges = graph.get(
            "edges",
            graph.get("relationships", [])
        )

        node_lookup = {
            str(node.get("id")): node
            for node in nodes
            if isinstance(node, dict) and node.get("id") is not None
        }

        def entity_name(entity_id):
            node = node_lookup.get(str(entity_id), {})
            return str(
                node.get("canonical_name")
                or node.get("name")
                or node.get("label")
                or entity_id
                or "Unknown"
            )

        items = []

        for edge in edges:
            if not isinstance(edge, dict):
                continue

            source_id = edge.get("source")
            target_id = edge.get("target")
            relation = edge.get("relation", "UNKNOWN")
            evidence = edge.get("evidence", [])

            item = {
                "id": edge.get("id"),
                "source": source_id,
                "source_name": entity_name(source_id),
                "target": target_id,
                "target_name": entity_name(target_id),
                "relation": relation,
                "confidence": edge.get("confidence"),
                "evidence": evidence,
                "validation_status": "UNVALIDATED"
            }

            if q:
                searchable = (
                    f"{item['source_name']} "
                    f"{item['target_name']} "
                    f"{relation} "
                    f"{evidence}"
                ).lower()

                if q.lower() not in searchable:
                    continue

            items.append(item)

        limit = max(1, min(limit, 500))

        return {
            "count": len(items),
            "relationships": items[:limit],
            "validation_note": graph.get(
                "metadata", {}
            ).get(
                "relationship_note",
                "Extracted relationships require medical validation."
            )
        }

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Unable to load graph relationships: {exc}"
        ) from exc
@app.get("/api/entities")
def entities(limit: int = 100, q: str = ""):
    items = list_from(read_json(ENTITIES_FILE))

    def label(item):
        if isinstance(item, str):
            return item
        if isinstance(item, dict):
            return str(
                item.get("canonical_name")
                or item.get("name")
                or item.get("label")
                or ""
            )
        return str(item)

    if q:
        items = [
            item for item in items
            if q.lower() in label(item).lower()
        ]

    limit = max(1, min(limit, 500))
    return {"count": len(items), "entities": items[:limit]}


# =========================================================
# INDEPENDENT GRAPH REASONING API
# =========================================================

@app.post("/api/graph-reasoning/question")
def graph_reasoning_question(payload: GraphReasoningRequest):
    try:
        service = get_graph_reasoning_service()

        result = service.question_reasoning(
            question=payload.question,
            max_hops=payload.max_hops,
            max_paths=payload.max_paths,
        )

        return result

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        print(
            f"Graph reasoning question failed: "
            f"{type(exc).__name__}: {exc}"
        )

        raise HTTPException(
            status_code=503,
            detail="Unable to complete graph-based reasoning.",
        ) from exc

from backend.graph_reasoning_service import GraphReasoningService

_graph_reasoning_service = None


def get_graph_reasoning_service():
    global _graph_reasoning_service

    if _graph_reasoning_service is None:
        try:
            _graph_reasoning_service = GraphReasoningService()
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Graph reasoning service unavailable: {exc}",
            ) from exc

    return _graph_reasoning_service


@app.get("/api/graph-reasoning/stats")
def graph_reasoning_stats():
    service = get_graph_reasoning_service()
    return service.get_graph_stats()
@app.get("/api/graph-reasoning/entities")
def graph_reasoning_entities():
    service = get_graph_reasoning_service()
    entities = service.get_all_entities()

    return {
        "count": len(entities),
        "entities": entities
    }

@app.get("/api/graph-reasoning/search")
def graph_reasoning_search(q: str, limit: int = 20):
    if not q.strip():
        raise HTTPException(
            status_code=422,
            detail="Enter an entity name to search.",
        )

    service = get_graph_reasoning_service()

    return {
        "count": len(service.search_entities(q, limit)),
        "entities": service.search_entities(q, limit),
    }


@app.get("/api/graph-reasoning/relationships")
def graph_reasoning_relationships(entity: str):
    try:
        service = get_graph_reasoning_service()
        return service.get_direct_relationships(entity)

    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc


@app.get("/api/graph-reasoning/paths")
def graph_reasoning_paths(
    entity: str,
    max_hops: int = 3,
    max_paths: int = 100,
):
    try:
        service = get_graph_reasoning_service()

        return service.discover_paths(
            entity,
            max_hops=max_hops,
            max_paths=max_paths,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc
@app.post("/api/ask")
def ask(
    payload: AskRequest,
    background_tasks: BackgroundTasks,
):
    question = payload.question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Please enter a medical question.",
        )

    try:
        # Generate the medical answer using the existing
        # FAISS + Neo4j + SPARQL + Qwen pipeline.
        result = answer_question(question)

        # Create a unique background image job.
        job_id = uuid.uuid4().hex

        IMAGE_JOBS[job_id] = {
            "status": "pending",
            "images": [],
        }
        print("IMAGE JOB CREATED:", job_id)
        print("CURRENT IMAGE JOBS:", list(IMAGE_JOBS.keys()))

        # Generate all three medical illustrations
        # after returning the answer.
        background_tasks.add_task(
            run_image_generation,
            job_id,
            question,
            result.get("answer", ""),
            result.get("sources", []),
        )

        # Send the job ID to the frontend for polling.
        result["images"] = []
        result["image_job_id"] = job_id

        return result

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc

    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        # Details are logged in the backend terminal.
        print(
            f"Medical QA request failed: "
            f"{type(exc).__name__}: {exc}"
        )

        raise HTTPException(
            status_code=503,
            detail=(
                "The medical QA service could not complete "
                "this request. Check the backend terminal "
                "and confirm Ollama is running."
            ),
        ) from exc    
    