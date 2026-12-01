import json
from pathlib import Path

from src.nlp.ner import extract_entities


DATASET_PATH = Path(
    "data/final/government_data_tokenized.jsonl"
)


def load_dataset():
    records = []

    with DATASET_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            if not line.strip():
                continue

            records.append(
                json.loads(line)
            )

    return records


def test_final_dataset_exists():

    assert DATASET_PATH.exists()


def test_final_dataset_has_1202_records():

    records = load_dataset()

    assert len(records) == 1202


def test_ner_on_final_dataset():

    records = load_dataset()

    total_records = len(records)

    processed = 0
    failed = 0
    total_entities = 0

    language_counts = {}

    entity_counts = {
        "PERSON": 0,
        "ORGANIZATION": 0,
        "LOCATION": 0,
    }

    valid_labels = {
        "PERSON",
        "ORGANIZATION",
        "LOCATION",
    }

    print("\n")
    print("=" * 60)
    print("STARTING REAL DATA NER VALIDATION")
    print("=" * 60)
    print(f"Total records to process: {total_records}")
    print("=" * 60)

    for index, record in enumerate(
        records,
        start=1
    ):

        text = record.get(
            "Text",
            ""
        )

        language = record.get(
            "Detected_Language"
        )

        # ----------------------------------------------------
        # Validate record
        # ----------------------------------------------------

        if not text.strip():

            failed += 1
            continue

        if language not in {
            "hi",
            "en",
            "mr",
        }:

            failed += 1
            continue

        # ----------------------------------------------------
        # Run NER
        # ----------------------------------------------------

        result = extract_entities(
            text=text,
            language=language
        )

        processed += 1

        # ----------------------------------------------------
        # Validate result structure
        # ----------------------------------------------------

        assert isinstance(
            result,
            dict
        )

        assert result["language"] == language

        assert result["text"] == text

        assert isinstance(
            result["entities"],
            list
        )

        # ----------------------------------------------------
        # Language statistics
        # ----------------------------------------------------

        language_counts[language] = (
            language_counts.get(
                language,
                0
            ) + 1
        )

        # ----------------------------------------------------
        # Entity statistics
        # ----------------------------------------------------

        for entity in result["entities"]:

            assert isinstance(
                entity,
                dict
            )

            assert "text" in entity

            assert "label" in entity

            assert isinstance(
                entity["text"],
                str
            )

            assert entity["text"].strip()

            assert entity["label"] in valid_labels

            total_entities += 1

            entity_counts[
                entity["label"]
            ] += 1

        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        if (
            index % 100 == 0
            or index == total_records
        ):

            print(
                f"Processed: {index}/{total_records} "
                f"({index / total_records * 100:.1f}%) "
                f"| Entities: {total_entities}"
            )

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    assert processed > 0

    assert failed == 0

    assert processed == len(records)

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n")
    print("=" * 60)
    print("REAL DATA NER VALIDATION COMPLETE")
    print("=" * 60)

    print(
        f"Total records      : {len(records)}"
    )

    print(
        f"Processed records  : {processed}"
    )

    print(
        f"Failed records     : {failed}"
    )

    print(
        f"Total entities     : {total_entities}"
    )

    print("\nLanguage distribution:")

    for language, count in sorted(
        language_counts.items()
    ):

        print(
            f"  {language}: {count}"
        )

    print("\nEntity distribution:")

    for label, count in entity_counts.items():

        print(
            f"  {label}: {count}"
        )

    print("=" * 60)