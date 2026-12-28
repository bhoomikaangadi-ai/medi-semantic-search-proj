
import os
import json
import ollama

from neo4j_medical_retriever import Neo4jMedicalRetriever


# ==========================================================
# CONFIGURATION
# ==========================================================

OLLAMA_MODEL = "qwen2.5:7b"

RETRIEVAL_LIMIT = 10
MAX_CONTEXT_CHUNKS = 8
MAX_CHARS_PER_CHUNK = 5000


# ==========================================================
# DISPLAY HELPERS
# ==========================================================

def line():
    print("=" * 90)


def section(title):
    print(f"\n{title}")
    print("-" * 90)


def safe_list(value):
    return value if isinstance(value, list) else []


# ==========================================================
# FORMAT RETRIEVED EVIDENCE
# ==========================================================

def prepare_evidence(results):

    documents = results.get("document_evidence") or []

    # Use the ranked document evidence as the primary source.
    selected = documents[:MAX_CONTEXT_CHUNKS]

    evidence_blocks = []
    citations = []

    for index, item in enumerate(selected, start=1):

        text = str(item.get("text") or "").strip()

        if not text:
            continue

        document = item.get("document") or "Unknown document"
        source = item.get("source") or "Unknown source"
        chunk_id = item.get("chunk_id") or item.get("chunk_name") or "Unknown"
        relevance = item.get("relevance_score", "N/A")

        citation_id = f"S{len(citations) + 1}"

        citation = {
            "citation_id": citation_id,
            "document": document,
            "source": source,
            "chunk_id": chunk_id,
            "document_path": item.get("document_path"),
            "relevance_score": relevance,
        }

        citations.append(citation)

        evidence_blocks.append(
            f"""
[{citation_id}]
Document: {document}
Source: {source}
Chunk ID: {chunk_id}
Relevance: {relevance}

Medical Evidence:
{text[:MAX_CHARS_PER_CHUNK]}
"""
        )

    return evidence_blocks, citations


# ==========================================================
# FORMAT KNOWLEDGE GRAPH INFORMATION
# ==========================================================

def prepare_graph_context(results):

    graph_sections = {}

    categories = [
        "medical_entities",
        "related_conditions",
        "related_symptoms",
        "medication_evidence",
        "treatment_evidence",
        "laboratory_evidence",
        "diagnosis_evidence",
        "prevention_evidence",
        "ontology_evidence",
    ]

    for category in categories:

        items = results.get(category) or []

        if items:
            graph_sections[category] = items

    return json.dumps(
        graph_sections,
        indent=2,
        ensure_ascii=False,
        default=str
    )


# ==========================================================
# BUILD MEDICAL RAG PROMPT
# ==========================================================

def build_prompt(query, evidence_blocks, graph_context, citations):

    evidence_text = "\n".join(evidence_blocks)

    citation_rules = "\n".join(
        f"[{c['citation_id']}] = {c['document']}, "
        f"Chunk {c['chunk_id']}"
        for c in citations
    )

    return f"""
You are a Medical Graph RAG Assistant.

Your task is to answer the user's medical question using
the retrieved medical evidence and knowledge graph context.

STRICT EVIDENCE RULES:

1. Use the retrieved document evidence as the primary
   authority for factual medical claims.

2. Use graph information to provide relevant medical
   relationships and context.

3. Do not invent clinical facts, diagnostic criteria,
   medication doses, treatment protocols, or statistics.

4. If the retrieved evidence does not contain enough
   information, clearly state that the evidence is
   insufficient.

5. Distinguish between information explicitly stated
   in documents and relationships retrieved from the graph.

6. Do not treat an unvalidated graph relationship as
   clinically confirmed evidence.

7. Cite factual medical statements using the source IDs
   provided, for example [S1] or [S2].

8. Never invent citation IDs.

9. Do not claim that a source supports information that
   does not appear in its retrieved text.

ANSWER FORMAT:

1. Direct Answer
   Give a concise answer to the question.

2. Detailed Medical Explanation
   Use clear headings and bullet points where appropriate.

3. Relevant Medical Graph Concepts
   Include only concepts relevant to the question.

4. Evidence Limitations
   Mention important information not established by
   the retrieved evidence.

5. Conclusion
   Provide a short summary.

USER QUESTION:
{query}

RETRIEVED DOCUMENT EVIDENCE:
{evidence_text}

KNOWLEDGE GRAPH CONTEXT:
{graph_context}

AVAILABLE SOURCE REFERENCES:
{citation_rules}

Generate an evidence-grounded answer.
"""


# ==========================================================
# GENERATE ANSWER USING OLLAMA
# ==========================================================

def generate_answer(prompt):

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an evidence-grounded medical "
                    "information assistant. Never fabricate "
                    "medical evidence or citations."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        options={
            "temperature": 0.1,
        },
    )

    return response["message"]["content"]


# ==========================================================
# DISPLAY SOURCES
# ==========================================================

def display_sources(citations):

    section("Retrieved Medical Sources")

    if not citations:
        print("No document sources were retrieved.")
        return

    for citation in citations:

        print(
            f"[{citation['citation_id']}] "
            f"{citation['document']}"
        )

        print(f"    Source: {citation['source']}")
        print(f"    Chunk: {citation['chunk_id']}")
        print(f"    Relevance: {citation['relevance_score']}")

        if citation.get("document_path"):
            print(
                f"    Document Path: "
                f"{citation['document_path']}"
            )

        print()


# ==========================================================
# DISPLAY GRAPH CONCEPTS
# ==========================================================

def display_graph(results):

    section("Knowledge Graph Information")

    categories = [
        "medical_entities",
        "related_conditions",
        "related_symptoms",
        "medication_evidence",
        "treatment_evidence",
        "laboratory_evidence",
        "diagnosis_evidence",
        "prevention_evidence",
        "ontology_evidence",
    ]

    total = 0

    for category in categories:

        items = results.get(category) or []

        if not items:
            continue

        print(f"\n{category.replace('_', ' ').title()}:")

        for item in items[:5]:

            if isinstance(item, dict):

                name = (
                    item.get("name")
                    or item.get("canonical_name")
                    or item.get("concept_name")
                    or item.get("entity_name")
                    or item.get("cui")
                    or json.dumps(
                        item,
                        ensure_ascii=False,
                        default=str
                    )
                )

                print(f"  - {name}")

            else:
                print(f"  - {item}")

            total += 1

    print(f"\nTotal graph records displayed: {total}")


# ==========================================================
# MAIN APPLICATION
# ==========================================================

def main():

    retriever = None

    try:

        print("\n" + "=" * 90)
        print("MEDICAL GRAPH RAG ASSISTANT")
        print("=" * 90)

        print("\nConnecting to Neo4j...")

        retriever = Neo4jMedicalRetriever()

        print("\nChecking Ollama model...")

        ollama.show(OLLAMA_MODEL)

        print(f"Model available: {OLLAMA_MODEL}")

        print("\nSystem Ready!")

        while True:

            query = input(
                "\nMedical Question (type 'exit' to quit): "
            ).strip()

            if query.lower() in {"exit", "quit"}:
                print("\nThank you for using Medical Graph RAG.")
                break

            if not query:
                print("Please enter a medical question.")
                continue

            try:

                # ------------------------------------------
                # 1. NEO4J RETRIEVAL
                # ------------------------------------------

                print("\nRetrieving medical graph evidence...")

                results = retriever.retrieve_medical_context(
                    query,
                    limit=RETRIEVAL_LIMIT
                )

                # ------------------------------------------
                # 2. PREPARE EVIDENCE
                # ------------------------------------------

                evidence_blocks, citations = prepare_evidence(
                    results
                )

                graph_context = prepare_graph_context(
                    results
                )

                # ------------------------------------------
                # 3. CHECK EVIDENCE
                # ------------------------------------------

                if not evidence_blocks:

                    print(
                        "\nNo usable document evidence was "
                        "retrieved for this question."
                    )

                    print(
                        "A reliable evidence-grounded answer "
                        "cannot be generated."
                    )

                    display_graph(results)
                    continue

                prompt = build_prompt(
                    query,
                    evidence_blocks,
                    graph_context,
                    citations
                )

                # ------------------------------------------
                # 4. OLLAMA GENERATION
                # ------------------------------------------

                print("\nGenerating medical answer with Ollama...")

                answer = generate_answer(prompt)

                # ------------------------------------------
                # 5. DISPLAY ANSWER
                # ------------------------------------------

                print("\n")
                line()

                print("MEDICAL GRAPH RAG ANSWER")

                line()

                print(f"\nQuestion: {query}")

                section("AI Medical Overview")

                print(answer)

                # ------------------------------------------
                # 6. DISPLAY SOURCES
                # ------------------------------------------

                display_sources(citations)

                # ------------------------------------------
                # 7. DISPLAY GRAPH
                # ------------------------------------------

                display_graph(results)

                # ------------------------------------------
                # 8. SUMMARY
                # ------------------------------------------

                section("Search Summary")

                print(
                    f"Document evidence: "
                    f"{len(results.get('document_evidence') or [])}"
                )

                print(
                    f"Sources used: {len(citations)}"
                )

                print(
                    f"Query intents: "
                    f"{results.get('query_intents', [])}"
                )

                line()

            except Exception as error:

                print("\nError processing question:")
                print(f"{type(error).__name__}: {error}")

    except Exception as error:

        print("\nApplication initialization failed:")
        print(f"{type(error).__name__}: {error}")

    finally:

        if retriever is not None:
            retriever.close()
            print("\nNeo4j connection closed.")


# ==========================================================
# ENTRY POINT
# ==========================================================

if __name__ == "__main__":
    main()
