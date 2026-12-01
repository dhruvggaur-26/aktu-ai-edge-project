import json
from pathlib import Path
from yake import KeywordExtractor


DATA_PATH = Path("data/final/government_data_tokenized.jsonl")

SAMPLE_PER_LANGUAGE = 20

LANGUAGE_MAP = {
    "en": [],
    "hi": [],
    "mr": [],
}


def load_sample_records():
    records = []

    with DATA_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            language = record.get("Detected_Language")

            if language in LANGUAGE_MAP:
                if len(LANGUAGE_MAP[language]) < SAMPLE_PER_LANGUAGE:
                    LANGUAGE_MAP[language].append(record)

            if all(
                len(LANGUAGE_MAP[lang]) >= SAMPLE_PER_LANGUAGE
                for lang in LANGUAGE_MAP
            ):
                break

    for lang in LANGUAGE_MAP:
        records.extend(LANGUAGE_MAP[lang])

    return records


def run_experiment(record, n):
    language = record["Detected_Language"]
    text = record["Text"]

    extractor = KeywordExtractor(
        lan=language,
        n=n,
        top=10,
        dedup_lim=0.9,
    )

    return extractor.extract_keywords(text)


def main():
    records = load_sample_records()

    print("=" * 80)
    print("YAKE KEY PHRASE BASELINE EXPERIMENT")
    print("=" * 80)
    print(f"Total sample records : {len(records)}")
    print("EN=20 | HI=20 | MR=20")
    print()

    for language in ["en", "hi", "mr"]:
        print("\n" + "#" * 80)
        print(f"LANGUAGE: {language.upper()}")
        print("#" * 80)

        language_records = [
            r for r in records
            if r["Detected_Language"] == language
        ]

        for index, record in enumerate(language_records, start=1):
            print("\n" + "-" * 80)
            print(f"{index}. ID: {record['ID']}")
            print(f"Title: {record['Title']}")
            print(f"Text: {record['Text'][:300]}...")

            for n in [1, 2, 3]:
                results = run_experiment(record, n)

                print(f"\nYAKE n={n}:")
                for keyword, score in results:
                    print(f"  {keyword!r} -> {score:.4f}")


if __name__ == "__main__":
    main()