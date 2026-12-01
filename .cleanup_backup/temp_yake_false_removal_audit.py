import json
import re
from collections import defaultdict

DATASET = "data/final/government_data_tokenized.jsonl"

BLACKLIST = {
    "en": {
        "click",
        "today",
        "yesterday",
        "description",
        "newly",
    },
    "hi": {
        "उन्होंने",
        "दोनों",
        "करेंगे",
        "चाहिए",
        "हमारे",
        "मैं",
    },
    "mr": {
        "आहे",
        "केले",
        "सांगितले",
        "त्यांनी",
        "करण्यात",
        "आहेत",
        "होते",
        "यावेळी",
        "आले",
        "म्हणाले",
        "केली",
        "यांची",
        "दिली",
    },
}


def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


def show_context(text, term, window=100):
    text = normalize(text)

    # Case-insensitive for English, exact for Indic languages
    flags = re.IGNORECASE if term.isascii() else 0
    match = re.search(re.escape(term), text, flags)

    if not match:
        return text[:250]

    start = max(0, match.start() - window)
    end = min(len(text), match.end() + window)

    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""

    return prefix + text[start:end] + suffix


records = []

with open(DATASET, encoding="utf-8") as f:
    for line in f:
        records.append(json.loads(line))


hits = defaultdict(list)

for record in records:
    language = record.get("Detected_Language")
    text = record.get("Text", "")

    if language not in BLACKLIST:
        continue

    for term in BLACKLIST[language]:
        flags = re.IGNORECASE if term.isascii() else 0

        if re.search(r"\b" + re.escape(term) + r"\b", text, flags):
            hits[(language, term)].append(record)


for language in ["en", "hi", "mr"]:
    print("\n" + "=" * 70)
    print(language.upper())
    print("=" * 70)

    terms = sorted(BLACKLIST[language])

    for term in terms:
        matched = hits[(language, term)]

        print(f"\n[{term}]  occurrences: {len(matched)}")

        # Show maximum 5 examples per term
        for i, record in enumerate(matched[:5], 1):
            print(f"\n  Example {i}")
            print(f"  ID    : {record.get('ID')}")
            print(f"  Title : {record.get('Title', '')}")
            print(f"  Text  : {show_context(record.get('Text', ''), term)}")