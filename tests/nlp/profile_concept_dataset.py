import json
from collections import Counter
from pathlib import Path
from statistics import mean, median


DATA_PATH = Path("data/final/government_data_tokenized.jsonl")


def load_records():
    records = []

    with DATA_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line:
                records.append(json.loads(line))

    return records


def main():
    records = load_records()

    print("=" * 70)
    print("CONCEPT DISCOVERY DATASET PROFILE")
    print("=" * 70)

    print(f"\nTotal records: {len(records)}")

    # ---------------------------------------------------------
    # Language
    # ---------------------------------------------------------
    language_counts = Counter(
        record.get("Detected_Language", record.get("Language"))
        for record in records
    )

    print("\nLanguage distribution:")
    for language, count in sorted(language_counts.items()):
        print(f"  {language}: {count}")

    # ---------------------------------------------------------
    # Category
    # ---------------------------------------------------------
    category_counts = Counter(
        record.get("Category", "UNKNOWN")
        for record in records
    )

    print("\nCategory distribution:")
    for category, count in category_counts.most_common():
        print(f"  {category}: {count}")

    # ---------------------------------------------------------
    # Department
    # ---------------------------------------------------------
    department_counts = Counter(
        record.get("Department", "UNKNOWN")
        for record in records
    )

    print("\nTop departments:")
    for department, count in department_counts.most_common(20):
        print(f"  {department}: {count}")

    # ---------------------------------------------------------
    # Text length
    # ---------------------------------------------------------
    text_lengths = [
        len(record.get("Text", "").strip())
        for record in records
    ]

    print("\nText length statistics (characters):")

    if text_lengths:
        print(f"  Minimum : {min(text_lengths)}")
        print(f"  Maximum : {max(text_lengths)}")
        print(f"  Mean    : {mean(text_lengths):.2f}")
        print(f"  Median  : {median(text_lengths):.2f}")

    # ---------------------------------------------------------
    # Empty / very short texts
    # ---------------------------------------------------------
    empty_texts = sum(
        1 for record in records
        if not record.get("Text", "").strip()
    )

    short_texts = sum(
        1 for record in records
        if 0 < len(record.get("Text", "").strip()) < 100
    )

    print("\nText quality:")
    print(f"  Empty texts (<1 char) : {empty_texts}")
    print(f"  Short texts (<100)    : {short_texts}")

    # ---------------------------------------------------------
    # Duplicate IDs
    # ---------------------------------------------------------
    ids = [record.get("ID") for record in records]
    duplicate_ids = [
        item
        for item, count in Counter(ids).items()
        if count > 1
    ]

    print("\nDuplicate IDs:")
    print(f"  {len(duplicate_ids)}")

    # ---------------------------------------------------------
    # Duplicate texts
    # ---------------------------------------------------------
    texts = [
        record.get("Text", "").strip()
        for record in records
    ]

    duplicate_texts = [
        item
        for item, count in Counter(texts).items()
        if item and count > 1
    ]

    print("\nDuplicate non-empty texts:")
    print(f"  {len(duplicate_texts)}")

    print("\n" + "=" * 70)
    print("PROFILE COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()