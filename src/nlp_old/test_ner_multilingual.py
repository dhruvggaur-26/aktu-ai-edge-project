import json
from collections import defaultdict
from pathlib import Path

from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline


# -----------------------------
# 1. Paths
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "pytorch" / "indic_ner_final"
DATA_PATH = PROJECT_ROOT / "data" / "final" / "government_data_tokenized.jsonl"


# -----------------------------
# 2. Correct label mapping
#    From train_ner.py
# -----------------------------
LABEL_MAP = {
    "LABEL_0": "B-LOC",
    "LABEL_1": "B-ORG",
    "LABEL_2": "B-PER",
    "LABEL_3": "I-LOC",
    "LABEL_4": "I-ORG",
    "LABEL_5": "I-PER",
    "LABEL_6": "O",
}


# -----------------------------
# 3. Load model
# -----------------------------
print("Loading NER model...")

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
)

model = AutoModelForTokenClassification.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
)

ner = pipeline(
    "ner",
    model=model,
    tokenizer=tokenizer,
    aggregation_strategy="simple"
)

print("Model loaded successfully.\n")


# -----------------------------
# 4. Load dataset
# -----------------------------
records = []

with open(DATA_PATH, "r", encoding="utf-8") as f:
    for line in f:
        records.append(json.loads(line))


# -----------------------------
# 5. Select 5 records/language
# -----------------------------
by_language = defaultdict(list)

for record in records:
    language = record.get(
        "Detected_Language",
        record.get("Language", "")
    )

    if language in {"hi", "en", "mr"}:
        by_language[language].append(record)


# -----------------------------
# 6. Run NER
# -----------------------------
for language in ["hi", "en", "mr"]:

    print("\n" + "=" * 70)
    print(f"LANGUAGE: {language.upper()}")
    print("=" * 70)

    for record in by_language[language][:5]:

        record_id = record.get("ID", "UNKNOWN")
        title = record.get("Title", "")

        text = record.get("Text", record.get("text", ""))

        # Keep test manageable
        text = text[:1000]

        print(f"\nID: {record_id}")
        print(f"TITLE: {title}")

        results = ner(text)

        if not results:
            print("Entities: NONE")
            continue

        print("Entities:")

        for entity in results:
            raw_label = entity.get("entity_group", "")
            readable_label = LABEL_MAP.get(raw_label, raw_label)

            print(
                f"  {entity['word']!r:25} "
                f"| {raw_label:8} "
                f"| {readable_label:8} "
                f"| score={entity['score']:.3f}"
            )