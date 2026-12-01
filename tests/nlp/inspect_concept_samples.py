import json
from pathlib import Path


INPUT_PATH = Path(
    "data/final/concept_evaluation_candidates.jsonl"
)

BATCH_SIZE = 20


def load_records():
    records = []

    with INPUT_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line:
                records.append(json.loads(line))

    return records


def print_batch(records, start, end):
    print("=" * 100)
    print(f"CONCEPT EVALUATION CANDIDATES: {start + 1}-{end}")
    print("=" * 100)

    for index, record in enumerate(
        records[start:end],
        start=start + 1
    ):
        print()
        print(f"[{index}]")
        print(f"ID       : {record.get('ID')}")
        print(f"Language : {record.get('Language')}")
        print(f"Category : {record.get('Category')}")
        print(f"Title    : {record.get('Title')}")

        text = record.get("Text", "").strip()

        # Keep output manageable while preserving enough context.
        preview = text[:1500].replace("\n", " ")

        print(f"Text     : {preview}")

        if len(text) > 1500:
            print(
                f"... [text truncated; total characters: {len(text)}]"
            )

        print("-" * 100)


def main():
    records = load_records()

    print(f"Loaded candidates: {len(records)}")

    if len(records) != 60:
        raise ValueError(
            f"Expected 60 candidates, found {len(records)}"
        )

   # Batch 2: records 41-60
    print_batch(
       records,
       start=41,
       end=min(60, len(records))
    )


if __name__ == "__main__":
    main()