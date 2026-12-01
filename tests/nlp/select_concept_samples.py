import json
import random
from collections import Counter, defaultdict
from pathlib import Path


INPUT_PATH = Path("data/final/government_data_tokenized.jsonl")
OUTPUT_PATH = Path("data/final/concept_evaluation_candidates.jsonl")

RANDOM_SEED = 42

TARGET_PER_LANGUAGE = 20
TOTAL_TARGET = 60


def load_records():
    records = []

    with INPUT_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line:
                records.append(json.loads(line))

    return records


def normalize_category(category):
    """
    Normalize only for sampling purposes.
    Original Module 1 data is NOT modified.
    """
    if not category:
        return "unknown"

    value = str(category).strip().lower()

    if value in {"government_press_release", "press release"}:
        return "press_release"

    if value in {"government_news", "news"}:
        return "news"

    if value in {"government_scheme", "scheme"}:
        return "scheme"

    if value == "government":
        return "government"

    return value


def get_language(record):
    return record.get(
        "Detected_Language",
        record.get("Language", "")
    ).strip().lower()


def get_text_length(record):
    return len(record.get("Text", "").strip())


def select_from_language(records, language, target_count, rng):
    """
    Select a diverse sample from one language.

    We first divide records into text-length buckets,
    then try to maintain category diversity inside those buckets.
    """

    language_records = [
        r for r in records
        if get_language(r) == language
    ]

    # Remove duplicate texts for candidate selection.
    unique_records = []
    seen_texts = set()

    for record in language_records:
        text = record.get("Text", "").strip()

        if not text:
            continue

        if text in seen_texts:
            continue

        seen_texts.add(text)
        unique_records.append(record)

    # ---------------------------------------------------------
    # Text length buckets
    # ---------------------------------------------------------
    short = []
    medium = []
    long = []

    for record in unique_records:
        length = get_text_length(record)

        if length < 1000:
            short.append(record)
        elif length < 3000:
            medium.append(record)
        else:
            long.append(record)

    rng.shuffle(short)
    rng.shuffle(medium)
    rng.shuffle(long)

    # ---------------------------------------------------------
    # Category buckets
    # ---------------------------------------------------------
    category_buckets = defaultdict(list)

    for record in unique_records:
        category = normalize_category(
            record.get("Category", "")
        )
        category_buckets[category].append(record)

    for bucket in category_buckets.values():
        rng.shuffle(bucket)

    selected = []
    selected_ids = set()

    # Desired rough length distribution:
    # 30% short, 50% medium, 20% long
    length_targets = [
        ("short", int(target_count * 0.30)),
        ("medium", int(target_count * 0.50)),
        ("long", target_count),
    ]

    length_sources = {
        "short": short,
        "medium": medium,
        "long": long,
    }

    # ---------------------------------------------------------
    # First pass: length diversity
    # ---------------------------------------------------------
    for bucket_name, target in length_targets:
        if bucket_name == "long":
            target = target_count - len(selected)

        source = length_sources[bucket_name]

        for record in source:
            if len(selected) >= target_count:
                break

            record_id = record.get("ID")

            if record_id in selected_ids:
                continue

            selected.append(record)
            selected_ids.add(record_id)

            if sum(
                1
                for r in selected
                if (
                    (bucket_name == "short" and get_text_length(r) < 1000)
                    or
                    (bucket_name == "medium"
                     and 1000 <= get_text_length(r) < 3000)
                    or
                    (bucket_name == "long"
                     and get_text_length(r) >= 3000)
                )
            ) >= target:
                break

    # ---------------------------------------------------------
    # Second pass: fill remaining slots using category diversity
    # ---------------------------------------------------------
    if len(selected) < target_count:
        categories = list(category_buckets.keys())
        rng.shuffle(categories)

        while len(selected) < target_count:
            added = False

            for category in categories:
                bucket = category_buckets[category]

                while bucket:
                    record = bucket.pop()

                    if record.get("ID") in selected_ids:
                        continue

                    selected.append(record)
                    selected_ids.add(record.get("ID"))
                    added = True
                    break

                if len(selected) >= target_count:
                    break

            if not added:
                break

    rng.shuffle(selected)

    return selected[:target_count]


def save_candidates(records):
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for record in records:
            output_record = {
                "ID": record.get("ID"),
                "Title": record.get("Title"),
                "Text": record.get("Text"),
                "Source": record.get("Source"),
                "Url": record.get("Url"),
                "Language": get_language(record),
                "Category": record.get("Category"),
                "Department": record.get("Department"),
                "Date_collected": record.get("Date_collected"),

                # IMPORTANT:
                # This is intentionally empty.
                # We will manually annotate concepts later.
                "Expected_Concepts": []
            }

            f.write(
                json.dumps(
                    output_record,
                    ensure_ascii=False
                ) + "\n"
            )


def print_summary(records):
    print("\n" + "=" * 70)
    print("CONCEPT DISCOVERY CANDIDATE DATASET")
    print("=" * 70)

    print(f"\nTotal selected: {len(records)}")

    language_counts = Counter(
        get_language(record)
        for record in records
    )

    print("\nLanguage distribution:")

    for language, count in sorted(language_counts.items()):
        print(f"  {language}: {count}")

    category_counts = Counter(
        normalize_category(
            record.get("Category", "")
        )
        for record in records
    )

    print("\nCategory distribution:")

    for category, count in category_counts.most_common():
        print(f"  {category}: {count}")

    print("\nText length distribution:")

    short = sum(
        get_text_length(r) < 1000
        for r in records
    )

    medium = sum(
        1000 <= get_text_length(r) < 3000
        for r in records
    )

    long = sum(
        get_text_length(r) >= 3000
        for r in records
    )

    print(f"  Short  (<1000) : {short}")
    print(f"  Medium (1000-2999): {medium}")
    print(f"  Long   (>=3000) : {long}")

    print("\nOutput:")
    print(f"  {OUTPUT_PATH}")

    print("\n" + "=" * 70)


def main():
    rng = random.Random(RANDOM_SEED)

    records = load_records()

    print(f"Loaded records: {len(records)}")

    if len(records) != 1202:
        raise ValueError(
            f"Expected 1202 records, found {len(records)}"
        )

    selected = []

    for language in ["hi", "en", "mr"]:
        language_selected = select_from_language(
            records=records,
            language=language,
            target_count=TARGET_PER_LANGUAGE,
            rng=rng,
        )

        selected.extend(language_selected)

    if len(selected) != TOTAL_TARGET:
        raise RuntimeError(
            f"Expected {TOTAL_TARGET} records, "
            f"selected {len(selected)}"
        )

    # Make sure IDs are unique.
    ids = [record.get("ID") for record in selected]

    if len(ids) != len(set(ids)):
        raise RuntimeError(
            "Duplicate IDs found in selected dataset."
        )

    save_candidates(selected)
    print_summary(selected)


if __name__ == "__main__":
    main()