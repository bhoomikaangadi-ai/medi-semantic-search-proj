
from backend.qa_service import (
    load_resources,
    select_evidence,
    retrieve_candidates,
    related_graph_context,
    build_chunk_node_id,
    rank_graph_facts_for_question,
)


# --------------------------------------------------
# 1. Load resources
# --------------------------------------------------

print("\nLoading medical resources...")

model, index, chunks, graph = load_resources()


# --------------------------------------------------
# 2. Define test question
# --------------------------------------------------

question = "What are the warning signs of severe dengue?"


# --------------------------------------------------
# 3. Retrieve candidate passages
# --------------------------------------------------

print("\nRetrieving candidate passages...")

candidates = retrieve_candidates(
    question,
    model,
    index,
    chunks,
)

# Handle empty retrieval results
if not candidates:
    print("No candidate passages retrieved.")
    raise SystemExit(0)


# --------------------------------------------------
# 4. Select relevant evidence
# --------------------------------------------------

selected = select_evidence(
    question,
    candidates,
    chunks,
)


print("\n--- RETRIEVAL DIAGNOSTICS ---")

print("Candidates:", len(candidates))
print("Selected passages:", len(selected))


# --------------------------------------------------
# 5. Resolve selected metadata to original chunks
# --------------------------------------------------

resolved_chunks = []

for item in selected:

    chunk_index = item.get("index")

    if not isinstance(chunk_index, int):
        print("Invalid chunk index:", chunk_index)
        continue

    if chunk_index < 0 or chunk_index >= len(chunks):
        print("Chunk index out of range:", chunk_index)
        continue

    original_chunk = chunks[chunk_index]

    resolved_chunks.append(original_chunk)


print("Resolved passages:", len(resolved_chunks))


if not resolved_chunks:
    print("No valid passages resolved.")
    raise SystemExit(0)


# --------------------------------------------------
# 6. Inspect first resolved chunk
# --------------------------------------------------

print("\n--- FIRST RESOLVED CHUNK ---")

first_chunk = resolved_chunks[0]

print("Source:", first_chunk.get("source"))
print("Document:", first_chunk.get("document"))
print("Document path:", first_chunk.get("document_path"))
print("Chunk ID:", first_chunk.get("chunk_id"))

print(
    "Generated graph ID:",
    build_chunk_node_id(first_chunk),
)


# --------------------------------------------------
# 7. Retrieve graph concepts from selected passages
# --------------------------------------------------

print("\n--- GRAPH LOOKUP RESULTS ---")

all_facts = []
total_facts = 0

for i, chunk in enumerate(resolved_chunks, start=1):

    facts = related_graph_context(
        chunk,
        graph,
    )

    total_facts += len(facts)

    all_facts.extend(facts)

    print(f"\nPassage {i}:")
    print("Graph facts:", len(facts))

    for fact in facts[:5]:

        print(
            fact.get("target_name"),
            "| Mention:",
            fact.get("mention_text"),
            "| Score:",
            round(float(fact.get("score", 0)), 3),
        )


print("\nTotal graph facts:", total_facts)


if not all_facts:
    print("No graph facts retrieved.")
    raise SystemExit(0)


# --------------------------------------------------
# 8. Rank graph facts according to the question
# --------------------------------------------------

print("\n--- QUESTION-AWARE GRAPH RANKING ---")

ranked_facts = rank_graph_facts_for_question(
    question=question,
    graph_facts=all_facts,
    model=model,
    limit=15,
)

print("Ranked graph facts:", len(ranked_facts))


# --------------------------------------------------
# 9. Display top-ranked graph facts
# --------------------------------------------------

print("\n--- RANKED GRAPH FACTS ---")

for rank, fact in enumerate(ranked_facts, start=1):

    print(f"\nRank {rank}")

    print("Concept:", fact.get("target_name"))

    print("Mention:", fact.get("mention_text"))

    print(
        "Semantic score:",
        round(float(fact.get("semantic_score", 0)), 3),
    )

    print(
        "Graph score:",
        round(float(fact.get("score", 0)), 3),
    )

    print(
        "Final score:",
        round(float(fact.get("final_score", 0)), 3),
    )

    print(
        "Mention context:",
        fact.get("mention_context", "")[:200],
    )


# --------------------------------------------------
# 10. Evaluate Top 15 Graph Facts
# --------------------------------------------------

print("\n========== TOP 15 GRAPH FACTS ==========")

top_facts = ranked_facts[:15]

for rank, fact in enumerate(top_facts, start=1):

    print(f"\n{'=' * 50}")

    print("Rank:", rank)

    print("Concept:", fact.get("target_name"))

    print("Mention:", fact.get("mention_text"))

    print(
        "Semantic Score:",
        round(float(fact.get("semantic_score", 0)), 3),
    )

    print(
        "Graph Score:",
        round(float(fact.get("score", 0)), 3),
    )

    print(
        "Final Score:",
        round(float(fact.get("final_score", 0)), 3),
    )

    print(
        "Context:",
        fact.get("mention_context", "")[:300],
    )


# --------------------------------------------------
# 11. Final summary
# --------------------------------------------------

print("\n--- FINAL SUMMARY ---")

print("Test question:", question)

print("Retrieved candidates:", len(candidates))

print("Selected passages:", len(resolved_chunks))

print("Total graph facts:", total_facts)

print("Ranked graph facts:", len(ranked_facts))

print("Evaluated top facts:", len(top_facts))

print("\nGraph ranking test completed.")
