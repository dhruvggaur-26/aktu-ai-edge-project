
import argparse
import json
import time
from collections import Counter
from pathlib import Path

from src.nlp.keyphrases import extract_keyphrases


DATA_PATH = Path("data/final/government_data_tokenized.jsonl")
REPORT_PATH = Path("reports/keyphrases_validation.json")

LANGUAGES = {"en", "hi", "mr"}
EXAMPLES_PER_LANGUAGE = 3


def main():
    parser = argparse.ArgumentParser(
        description="Validate multilingual keyphrase extraction on real data."
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process every supported record in the dataset.",
    )
    args = parser.parse_args()

    counts = Counter()
    successful = Counter()
    empty = Counter()
    failures = []
    examples = {}
    start = time.perf_counter()

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH.resolve()}"
        )

    # Default: select the first three records for each language.
    # --all: process all supported records.
    sample_limits = {
        language: EXAMPLES_PER_LANGUAGE for language in LANGUAGES
    }
    selected_records = []
    seen = Counter()

    with DATA_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                failures.append({
                    "line": line_number,
                    "language": "unknown",
                    "error": f"Invalid JSON: {exc}",
                })
                continue

            language = record.get("Detected_Language")

            if language not in LANGUAGES:
                continue

            if args.all:
                selected_records.append((line_number, record))
            elif seen[language] < sample_limits[language]:
                selected_records.append((line_number, record))
                seen[language] += 1

            if not args.all and all(
                seen[lang] >= sample_limits[lang]
                for lang in LANGUAGES
            ):
                break

    for line_number, record in selected_records:
        language = record.get("Detected_Language")
        text = record.get("Text", "")
        counts[language] += 1

        try:
            result = extract_keyphrases(
    text,
    language,
    title=record.get("Title", ""),
)
            phrases = result["keyphrases"]

            if phrases:
                successful[language] += 1

                language_examples = examples.setdefault(language, [])
                if len(language_examples) < EXAMPLES_PER_LANGUAGE:
                    language_examples.append({
                        "id": record.get("ID", ""),
                        "title": record.get("Title", ""),
                        "phrases": phrases,
                    })
            else:
                empty[language] += 1

        except Exception as exc:
            failures.append({
                "line": line_number,
                "id": record.get("ID", ""),
                "language": language,
                "error": repr(exc),
            })

        processed = sum(counts.values())
        if processed % 100 == 0:
            print(f"Processed {processed} records...")

    elapsed = time.perf_counter() - start

    total = sum(counts.values())
    total_successful = sum(successful.values())
    total_empty = sum(empty.values())

    report = {
        "dataset": str(DATA_PATH),
        "mode": "all" if args.all else "sample",
        "supported_records": total,
        "successful_outputs": total_successful,
        "empty_outputs": total_empty,
        "failure_count": len(failures),
        "runtime_seconds": round(elapsed, 2),
        "average_seconds_per_record": (
            round(elapsed / total, 3) if total else 0
        ),
        "languages": {},
        "failures": failures,
    }

    for language in ("en", "hi", "mr"):
        report["languages"][language] = {
            "records": counts[language],
            "non_empty": successful[language],
            "empty": empty[language],
            "examples": examples.get(language, []),
        }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("KEY PHRASE EXTRACTION — REAL DATA VALIDATION")
    print("=" * 65)
    print(f"Mode:                   {report['mode']}")
    print(f"Dataset:                {DATA_PATH}")
    print(f"Supported records:      {total}")
    print(f"Successful outputs:     {total_successful}")
    print(f"Empty outputs:          {total_empty}")
    print(f"Failures:               {len(failures)}")
    print(f"Runtime:                {elapsed:.2f} seconds")

    if total:
        print(f"Average time per record: {elapsed / total:.3f} seconds")

    for language in ("en", "hi", "mr"):
        print(f"\n{'-' * 65}")
        print(f"LANGUAGE: {language.upper()}")
        print(f"Records:    {counts[language]}")
        print(f"Non-empty:  {successful[language]}")
        print(f"Empty:      {empty[language]}")

        language_examples = examples.get(language, [])

        if language_examples:
            print("\nRepresentative examples:")

            for example in language_examples:
                print(f"\n  ID: {example['id']}")
                print(f"  Title: {example['title']}")
                print("  Keyphrases:")

                for item in example["phrases"]:
                    print(
                        f"    - {item['phrase']} "
                        f"(score={item['score']}, "
                        f"type={item['type']})"
                    )
        else:
            print("\nNo non-empty examples available.")

    if failures:
        print(f"\n{'-' * 65}")
        print(f"FAILURE DETAILS (first {min(10, len(failures))})")

        for failure in failures[:10]:
            print(failure)

    print(f"\nReport saved to: {REPORT_PATH.resolve()}")
    print("=" * 65)

    if total == 0:
        print("VALIDATION STATUS: NO SUPPORTED RECORDS FOUND")
    elif failures:
        print("VALIDATION STATUS: FAILURES DETECTED")
    elif total_empty:
        print("VALIDATION STATUS: COMPLETED WITH EMPTY OUTPUTS")
    else:
        print("VALIDATION STATUS: ALL SELECTED RECORDS PROCESSED")

    print("=" * 65)


if __name__ == "__main__":
    main()
