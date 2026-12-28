
import json
from pathlib import Path

import spacy
import scispacy
from scispacy.file_cache import DATASET_CACHE


def enable_cached_scispacy_resources():
    import scispacy.candidate_generation as candidate_generation
    import scispacy.linking as scispacy_linking

    original_cached_path = candidate_generation.cached_path
    cache_dir = Path(DATASET_CACHE)

    metadata_suffixes = (
        ".npz.json",
        ".bin.json",
        ".joblib.json",
        ".json.json",
        ".jsonl.json",
        ".tsv.json",
    )

    def cached_path_with_local_first(url_or_filename, cache_dir_arg=None):
        if isinstance(url_or_filename, Path):
            url_or_filename = str(url_or_filename)

        if (
            isinstance(url_or_filename, str)
            and url_or_filename.startswith(("http://", "https://"))
        ):
            directory = (
                Path(cache_dir_arg)
                if cache_dir_arg is not None
                else cache_dir
            )

            if directory.exists():
                for metadata_path in directory.glob("*.json"):
                    if not metadata_path.name.endswith(metadata_suffixes):
                        continue

                    try:
                        with metadata_path.open(
                            "r", encoding="utf-8"
                        ) as file:
                            metadata = json.load(file)
                    except (OSError, ValueError):
                        continue

                    if not isinstance(metadata, dict):
                        continue

                    if metadata.get("url") != url_or_filename:
                        continue

                    resource_path = Path(str(metadata_path)[:-5])

                    if resource_path.is_file():
                        print(
                            "Using cached SciSpacy resource:",
                            resource_path.name,
                        )
                        return str(resource_path)

        return original_cached_path(url_or_filename, cache_dir_arg)

    candidate_generation.cached_path = cached_path_with_local_first

    if hasattr(scispacy_linking, "cached_path"):
        scispacy_linking.cached_path = cached_path_with_local_first


MODEL_NAME = "en_core_sci_sm"

TEST_MENTIONS = [
    "normotensive shock",
    "compensated shock",
    "hypotensive shock",
    "protective immunity",
]

print("Loading SciSpacy model...")
nlp = spacy.load(MODEL_NAME)

if "scispacy_linker" not in nlp.pipe_names:
    print("Enabling local-first SciSpacy cache lookup...")
    enable_cached_scispacy_resources()

    print("Loading UMLS linker...")
    nlp.add_pipe(
        "scispacy_linker",
        config={
            "linker_name": "umls",
            "resolve_abbreviations": True,
        },
    )

linker = nlp.get_pipe("scispacy_linker")

for mention in TEST_MENTIONS:
    print("\n" + "=" * 70)
    print("MENTION:", mention)
    print("=" * 70)

    doc = nlp(mention)

    for ent in doc.ents:
        print("\nDetected text:", ent.text)
        candidates = ent._.kb_ents

        if not candidates:
            print("No UMLS candidates found.")
            continue

        for rank, (cui, score) in enumerate(candidates[:10], start=1):
            entity = linker.kb.cui_to_entity.get(cui)

            canonical_name = (
                getattr(entity, "canonical_name", None)
                if entity else None
            )
            semantic_types = (
                list(getattr(entity, "types", []) or [])
                if entity else []
            )

            print(
                f"{rank}. CUI: {cui} | "
                f"Name: {canonical_name} | "
                f"Score: {float(score):.6f} | "
                f"Semantic types: {semantic_types}"
            )

print("\nDiagnostic completed.")
