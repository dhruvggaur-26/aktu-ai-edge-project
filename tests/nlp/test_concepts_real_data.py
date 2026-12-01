import json
from collections import Counter

import pytest

from src.nlp.concepts import discover_concepts


DATASET_PATH = "data/final/government_data_tokenized.jsonl"

EXPECTED_RECORDS = 1202
SUPPORTED_LANGUAGES = {"hi", "en", "mr"}
EXPECTED_CONCEPT_COUNT = 2


def load_records():
    records = []

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if line:
                records.append(json.loads(line))

    return records


def test_concept_discovery_real_data():
    records = load_records()

    print("\n" + "=" * 75)
    print("CONCEPT DISCOVERY — REAL DATA VALIDATION")
    print("=" * 75)

    print(f"Total records      : {len(records)}")
    print(f"Expected records   : {EXPECTED_RECORDS}")

    assert len(records) == EXPECTED_RECORDS

    processed_records = 0
    failed_records = []

    language_counts = Counter()
    concept_counts = Counter()

    score_values = []

    for index, record in enumerate(records, start=1):

        record_id = record.get("ID")
        text = record.get("Text")
        language = record.get("Detected_Language")

        try:
            # ---------------------------------------------------------
            # Input validation
            # ---------------------------------------------------------

            assert record_id is not None
            assert isinstance(text, str)
            assert text.strip() != ""

            assert isinstance(language, str)
            language = language.lower().strip()

            assert language in SUPPORTED_LANGUAGES

            # ---------------------------------------------------------
            # Concept Discovery
            # ---------------------------------------------------------

            result = discover_concepts(
                text=text,
                language=language,
            )

            # ---------------------------------------------------------
            # Output validation
            # ---------------------------------------------------------

            assert isinstance(result, dict)

            assert result["language"] == language
            assert result["text"] == text

            assert "concepts" in result
            assert isinstance(result["concepts"], list)

            assert len(result["concepts"]) == EXPECTED_CONCEPT_COUNT

            concept_names = set()

            for concept in result["concepts"]:

                assert isinstance(concept, dict)

                assert "concept" in concept
                assert "score" in concept

                concept_name = concept["concept"]
                score = concept["score"]

                assert isinstance(concept_name, str)
                assert concept_name.strip() != ""

                assert isinstance(score, float)
                assert -1.0 <= score <= 1.0

                # No duplicate concepts
                assert concept_name not in concept_names
                concept_names.add(concept_name)

                concept_counts[concept_name] += 1
                score_values.append(score)

            language_counts[language] += 1
            processed_records += 1

            # Progress every 100 records
            if processed_records % 100 == 0:
                print(
                    f"Processed records : "
                    f"{processed_records}/{EXPECTED_RECORDS}"
                )

        except Exception as exc:
            failed_records.append(
                {
                    "index": index,
                    "ID": record_id,
                    "language": language,
                    "error": str(exc),
                }
            )

    # -----------------------------------------------------------------
    # Final validation
    # -----------------------------------------------------------------

    print("\n" + "=" * 75)
    print("VALIDATION SUMMARY")
    print("=" * 75)

    print(f"Total records      : {len(records)}")
    print(f"Processed records  : {processed_records}")
    print(f"Failed records     : {len(failed_records)}")

    print("\nLanguage distribution:")

    for language in sorted(SUPPORTED_LANGUAGES):
        print(
            f"  {language}: "
            f"{language_counts[language]}"
        )

    print("\nTop concept predictions:")

    for concept, count in concept_counts.most_common():
        print(
            f"  {concept}: {count}"
        )

    if score_values:
        print("\nScore statistics:")

        print(
            f"  Minimum score : {min(score_values):.4f}"
        )

        print(
            f"  Maximum score : {max(score_values):.4f}"
        )

        print(
            f"  Average score : "
            f"{sum(score_values) / len(score_values):.4f}"
        )

    if failed_records:
        print("\nFailed records:")

        for failure in failed_records[:20]:
            print(
                f"  {failure['ID']} "
                f"[{failure['language']}] "
                f"-> {failure['error']}"
            )

    # Every record must process successfully.
    assert processed_records == EXPECTED_RECORDS
    assert len(failed_records) == 0

    # All three expected languages should be represented.
    assert set(language_counts.keys()) == SUPPORTED_LANGUAGES

    # Exactly two concepts per processed record.
    assert sum(concept_counts.values()) == (
        EXPECTED_RECORDS * EXPECTED_CONCEPT_COUNT
    )

    print("\nPASSED")
    print("1202-record Concept Discovery validation completed.")