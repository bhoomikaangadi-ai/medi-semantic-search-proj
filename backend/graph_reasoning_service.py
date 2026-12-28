import re
import json
from collections import defaultdict, deque
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GRAPH_FILE = ROOT / "medical_knowledge_graph.json"


class GraphReasoningService:
    """
    Independent medical graph exploration and multi-hop reasoning.

    This module does not use the QA pipeline, retrieved passages,
    or language-model-generated answers.

    All multi-hop results are structural discoveries, not
    automatically validated medical conclusions.
    """

    def __init__(self, graph_file=DEFAULT_GRAPH_FILE):
        self.graph_file = Path(graph_file)
        self.nodes = {}
        self.edges = []
        self.outgoing = defaultdict(list)
        self.direct_pairs = set()

        self.load_graph()

    def load_graph(self):
        if not self.graph_file.is_file():
            raise FileNotFoundError(
                f"Medical knowledge graph not found: {self.graph_file}"
            )

        with self.graph_file.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise ValueError("Graph JSON must contain an object.")

        raw_nodes = data.get("nodes", [])
        raw_edges = data.get("edges", [])

        if not isinstance(raw_nodes, list):
            raise ValueError("Graph nodes must be a list.")

        if not isinstance(raw_edges, list):
            raise ValueError("Graph edges must be a list.")

        self.nodes = {}
        self.edges = []
        self.outgoing = defaultdict(list)
        self.direct_pairs = set()

        for node in raw_nodes:
            if not isinstance(node, dict):
                continue

            node_id = node.get("id") or node.get("cui")

            if node_id:
                self.nodes[str(node_id)] = node

        for edge in raw_edges:
            if not isinstance(edge, dict):
                continue

            source = edge.get("source")
            target = edge.get("target")
            relation = edge.get("relation")

            if not source or not target or not relation:
                continue

            source = str(source)
            target = str(target)

            if source not in self.nodes or target not in self.nodes:
                continue

            normalized = {
                "id": edge.get("id"),
                "source": source,
                "target": target,
                "relation": str(relation).strip().upper(),
                "confidence": edge.get("confidence"),
                "validation_status": (
                    edge.get("validation_status") or "UNVALIDATED"
                ),
                "evidence": edge.get("evidence", []),
            }

            self.edges.append(normalized)
            self.outgoing[source].append(normalized)
            self.direct_pairs.add((source, target))

        return self.get_graph_stats()
    
    def identify_entities_in_question(self, question):
        """
        Identify graph entities explicitly mentioned in a question.
        Uses existing entity names, canonical names and aliases.
        Does not invent entities.
        """
        question_lower = str(question or "").lower()
        matches = {}

        for entity_id, node in self.nodes.items():
            names = [
                node.get("canonical_name", ""),
                node.get("name", ""),
            ]

            mentions = node.get("mentions", [])
            if isinstance(mentions, list):
                names.extend(mentions)

            for name in names:
                name = str(name or "").strip()

                if len(name) < 3:
                    continue

                pattern = r"(?<!\w)" + re.escape(name.lower()) + r"(?!\w)"

                if re.search(pattern, question_lower):
                    matches[entity_id] = self.entity_details(entity_id)
                    break

        return sorted(
            matches.values(),
            key=lambda item: len(item["name"]),
            reverse=True
        )

    def question_reasoning(self, question, max_hops=3, max_paths=100):
        """
        Explore the existing medical knowledge graph using
        entities identified in a natural-language question.

        Results describe stored graph evidence, not medical advice.
        """
        question = str(question or "").strip()

        if not question:
            raise ValueError("Please enter a medical question.")

        identified_entities = self.identify_entities_in_question(question)

        if not identified_entities:
            return {
                "question": question,
                "identified_entities": [],
                "reasoning_statements": [],
                "entity_explorations": [],
                "result_status": "NO_ENTITIES_FOUND",
                "interpretation": (
                    "No known medical graph entities were identified "
                    "in the question. Try including a specific medical "
                    "condition, symptom, test, or medication name."
                ),
            }

        explorations = []
        statements = []
        seen_statements = set()

        identified_ids = {
            item["id"] for item in identified_entities
        }

        for entity in identified_entities:
            exploration = self.explore_entity(
                entity["id"],
                max_hops=max_hops,
                max_paths=max_paths,
            )

            explorations.append(exploration)

            direct = exploration["direct_relationships"]

            for relationship in (
                direct["outgoing_relationships"]
                + direct["incoming_relationships"]
            ):
                source = relationship["source"]["name"]
                target = relationship["target"]["name"]
                relation = relationship["relation"]

                statement = (
                    f"{source} has a stored graph relationship "
                    f"'{relation}' with {target}."
                )

                key = (
                    relationship["source"]["id"],
                    relation,
                    relationship["target"]["id"],
                )

                if key not in seen_statements:
                    seen_statements.add(key)

                    statements.append({
                        "statement": statement,
                        "source": relationship["source"],
                        "relation": relation,
                        "target": relationship["target"],
                        "validation_status": relationship[
                            "validation_status"
                        ],
                        "evidence_count": relationship["evidence_count"],
                        "evidence": relationship.get(
                            "evidence_preview", {}
                        ),
                        "classification": "DIRECT_RELATIONSHIP",
                    })

            paths = exploration["multi_hop_discovery"]["paths"]

            for path in paths:
                # Only include paths that connect two entities
                # explicitly identified in the user's question.
                if (
                    path["hop_count"] < 2
                    or path["end_entity"]["id"] not in identified_ids
                ):
                    continue

                names = [
                    item["name"] for item in path["entities"]
                ]

                statement = (
                    "A multi-hop graph path connects "
                    + " → ".join(names)
                    + "."
                )

                if statement not in seen_statements:
                    seen_statements.add(statement)

                    statements.append({
                        "statement": statement,
                        "validation_status": "UNVALIDATED_PATH",
                        "hop_count": path["hop_count"],
                        "relationships": path["relationships"],
                        "classification": "MULTI_HOP_PATH",
                        "interpretation": path["interpretation"],
                    })

        return {
            "question": question,
            "identified_entities": identified_entities,
            "reasoning_statements": statements,
            "entity_explorations": explorations,
            "result_status": (
                "GRAPH_FINDINGS_FOUND"
                if statements
                else "NO_RELEVANT_RELATIONSHIPS_FOUND"
            ),
            "interpretation": (
                "The statements describe relationships stored in the "
                "knowledge graph. They do not independently establish "
                "clinical effectiveness, medication safety, causation, "
                "or treatment recommendations."
            ),
        }

    def entity_name(self, entity_id):
        node = self.nodes.get(str(entity_id), {})

        return (
            node.get("canonical_name")
            or node.get("name")
            or str(entity_id)
        )

    def entity_details(self, entity_id):
        node = self.nodes.get(str(entity_id), {})

        return {
            "id": str(entity_id),
            "name": self.entity_name(entity_id),
            "ontology_class": node.get("ontology_class"),
            "semantic_types": node.get("semantic_types", []),
            "node_origin": node.get("node_origin"),
        }
    def get_all_entities(self):
        entities = [
        self.entity_details(entity_id)
        for entity_id in self.nodes
    ]

        return sorted(
        entities,
        key=lambda item: item["name"].lower()
    )

    def search_entities(self, query, limit=20):
        query = str(query or "").strip().lower()

        if not query:
            return []

        results = []

        for entity_id, node in self.nodes.items():
            names = [
                node.get("name", ""),
                node.get("canonical_name", ""),
            ]

            mentions = node.get("mentions", [])

            if isinstance(mentions, list):
                names.extend(mentions)

            matched_names = [
                str(name)
                for name in names
                if name and query in str(name).lower()
            ]

            if not matched_names:
                continue

            results.append({
                **self.entity_details(entity_id),
                "matched_names": list(dict.fromkeys(matched_names)),
            })

        results.sort(
            key=lambda item: (
                0 if item["name"].lower() == query else 1,
                item["name"].lower(),
            )
        )

        return results[:max(1, min(int(limit), 100))]

    def resolve_entity(self, entity):
        entity = str(entity or "").strip()

        if not entity:
            raise ValueError("An entity ID or name is required.")

        if entity in self.nodes:
            return entity

        matches = self.search_entities(entity, limit=20)

        exact_matches = [
            item for item in matches
            if item["name"].lower() == entity.lower()
        ]

        if len(exact_matches) == 1:
            return exact_matches[0]["id"]

        if len(matches) == 1:
            return matches[0]["id"]

        if len(matches) > 1:
            raise ValueError(
                "Entity name is ambiguous. Use an entity ID or a more "
                "specific name."
            )

        raise ValueError(f"Entity not found: {entity}")

    def format_relationship(self, edge):
        evidence = edge.get("evidence", [])

        first_evidence = (
            evidence[0] if isinstance(evidence, list) and evidence else {}
        )

        return {
            "source": self.entity_details(edge["source"]),
            "relation": edge["relation"],
            "target": self.entity_details(edge["target"]),
            "confidence_metadata": edge.get("confidence"),
            "validation_status": edge.get("validation_status"),
            "evidence_count": len(evidence)
            if isinstance(evidence, list) else 0,
            "evidence_preview": {
                "sentence": first_evidence.get("sentence", ""),
                "phrase": first_evidence.get("phrase", ""),
                "chunk_id": first_evidence.get("chunk_id"),
                "source_path": first_evidence.get("source_path", ""),
            },
            "classification": "STORED_RELATIONSHIP",
        }

    def get_direct_relationships(self, entity):
        entity_id = self.resolve_entity(entity)

        outgoing = [
            self.format_relationship(edge)
            for edge in self.outgoing.get(entity_id, [])
        ]

        incoming = []

        for edge in self.edges:
            if edge["target"] == entity_id:
                incoming.append({
                    "source": self.entity_details(edge["source"]),
                    "relation": edge["relation"],
                    "target": self.entity_details(edge["target"]),
                    "confidence_metadata": edge.get("confidence"),
                    "validation_status": edge.get("validation_status"),
                    "evidence_count": len(edge.get("evidence", [])),
                    "classification": "STORED_RELATIONSHIP",
                    "direction": "INCOMING",
                })

        for item in outgoing:
            item["direction"] = "OUTGOING"

        return {
            "entity": self.entity_details(entity_id),
            "outgoing_relationships": outgoing,
            "incoming_relationships": incoming,
            "total_direct_relationships": len(outgoing) + len(incoming),
        }

    def discover_paths(self, entity, max_hops=3, max_paths=100):
        entity_id = self.resolve_entity(entity)

        max_hops = max(1, min(int(max_hops), 4))
        max_paths = max(1, min(int(max_paths), 500))

        queue = deque([
            (entity_id, [entity_id], [])
        ])

        paths = []
        candidate_insights = []
        seen_candidates = set()

        while queue and len(paths) < max_paths:
            current_id, visited, path_edges = queue.popleft()

            if len(path_edges) >= max_hops:
                continue

            for edge in self.outgoing.get(current_id, []):
                next_id = edge["target"]

                # Avoid cycles within a path.
                if next_id in visited:
                    continue

                next_edges = path_edges + [edge]
                next_visited = visited + [next_id]

                path_relationships = [
                    {
                        "source": self.entity_details(item["source"]),
                        "relation": item["relation"],
                        "target": self.entity_details(item["target"]),
                        "validation_status": item.get(
                            "validation_status", "UNVALIDATED"
                        ),
                        "confidence_metadata": item.get("confidence"),
                    }
                    for item in next_edges
                ]

                path_item = {
                    "start_entity": self.entity_details(entity_id),
                    "end_entity": self.entity_details(next_id),
                    "hop_count": len(next_edges),
                    "entities": [
                        self.entity_details(item)
                        for item in next_visited
                    ],
                    "relationships": path_relationships,
                    "classification": (
                        "STORED_RELATIONSHIP"
                        if len(next_edges) == 1
                        else "MULTI_HOP_PATH"
                    ),
                    "interpretation": (
                        "Direct stored graph edge."
                        if len(next_edges) == 1
                        else (
                            "A directed structural path through stored "
                            "relationships. This does not establish a "
                            "new clinical relationship."
                        )
                    ),
                }

                paths.append(path_item)

                # A path to a node without a direct source-to-target
                # edge is a structural candidate, not a medical fact.
                if (
                    len(next_edges) >= 2
                    and (entity_id, next_id) not in self.direct_pairs
                ):
                    candidate_key = (entity_id, next_id)

                    if candidate_key not in seen_candidates:
                        seen_candidates.add(candidate_key)

                        candidate_insights.append({
                            "source": self.entity_details(entity_id),
                            "candidate_target": self.entity_details(next_id),
                            "discovery_type": "INDIRECT_GRAPH_CONNECTION",
                            "classification": "CANDIDATE_INSIGHT",
                            "path_hops": len(next_edges),
                            "reasoning_path": path_relationships,
                            "interpretation": (
                                "The entities are connected through "
                                "multiple directed relationships, but "
                                "no direct edge is stored between them. "
                                "This is a graph-discovered candidate, "
                                "not a validated clinical assertion."
                            ),
                            "clinical_validity": "NOT_ESTABLISHED",
                        })

                if len(paths) >= max_paths:
                    break

                if len(next_edges) < max_hops:
                    queue.append((
                        next_id,
                        next_visited,
                        next_edges,
                    ))

        return {
            "starting_entity": self.entity_details(entity_id),
            "max_hops": max_hops,
            "paths_discovered": len(paths),
            "paths": paths,
            "candidate_insights": candidate_insights,
            "candidate_insights_count": len(candidate_insights),
            "reasoning_notice": (
                "Paths describe graph connectivity only. Relationship "
                "composition does not prove causation, clinical "
                "association, or medical validity."
            ),
        }

    def explore_entity(self, entity, max_hops=3, max_paths=100):
        direct = self.get_direct_relationships(entity)

        paths = self.discover_paths(
            entity,
            max_hops=max_hops,
            max_paths=max_paths,
        )

        return {
            "entity": direct["entity"],
            "direct_relationships": direct,
            "multi_hop_discovery": paths,
            "graph_statistics": self.get_graph_stats(),
        }

    def get_graph_stats(self):
        return {
            "graph_file": str(self.graph_file),
            "entities": len(self.nodes),
            "relationships": len(self.edges),
            "entities_with_outgoing_relationships": len(self.outgoing),
            "unvalidated_relationships": sum(
                1 for edge in self.edges
                if edge.get("validation_status") == "UNVALIDATED"
            ),
        }


if __name__ == "__main__":
    service = GraphReasoningService()

    print("\n========== GRAPH REASONING SERVICE ==========")
    print(json.dumps(service.get_graph_stats(), indent=2))

    matches = service.search_entities("Dengue", limit=10)

    print("\n========== DENGUE ENTITY MATCHES ==========")
    print(json.dumps(matches, indent=2))

    if matches:
        selected = matches[0]

        print("\n========== ENTITY EXPLORATION ==========")
        result = service.explore_entity(
            selected["id"],
            max_hops=3,
            max_paths=100,
        )

        print(json.dumps(result, indent=2, ensure_ascii=False))
