import json
import re
from collections import Counter

from src.nlp.keywords import (
    BLACKLIST,
    SUPPORTED_LANGUAGES,
    extract_keywords,
)


DATA_PATH = "data/final/government_data_tokenized.jsonl"

EXPECTED_TOTAL = 1202

EXPECTED_LANGUAGES = {
    "en": 394,
    "hi": 506,
    "mr": 302,
}


def load_records():
    records = []

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line:
                records.append(json.loads(line))

    return records


def test_real_dataset_keywords():
    records = load_records()

    assert len(records) == EXPECTED_TOTAL

    language_counts = Counter(
        record["Detected_Language"]
        for record in records
    )

    assert dict(language_counts) == EXPECTED_LANGUAGES

    processed = 0
    failed = 0
    total_keywords = 0
    language_keyword_counts = Counter()

    for record in records:
        text = record.get("Text")
        language = record.get("Detected_Language")

        try:
            assert isinstance(text, str)
            assert text.strip()

            assert language in SUPPORTED_LANGUAGES

            result = extract_keywords(text, language)

            assert result["language"] == language
            assert result["text"] == text
            assert isinstance(result["keywords"], list)

            assert len(result["keywords"]) <= 10

            scores = []

            for item in result["keywords"]:
                assert set(item.keys()) == {
                    "keyword",
                    "score",
                }

                keyword = item["keyword"]
                score = item["score"]

                assert isinstance(keyword, str)
                assert keyword.strip()

                assert isinstance(score, float)

                # No punctuation-attached candidates at boundaries.
                assert not re.match(
                    r"^[.,!?;:'\"()\\[\\]{}<>।,॥:;!?]",
                    keyword,
                )

                assert not re.search(
                    r"[.,!?;:'\"()\\[\\]{}<>।,॥:;!?]$",
                    keyword,
                )

                # Final blacklist must not leak into output.
                assert keyword.lower() not in {
                    item.lower()
                    for item in BLACKLIST[language]
                }

                scores.append(score)

            # YAKE results must remain sorted by ascending score.
            assert scores == sorted(scores)

            processed += 1
            count = len(result["keywords"])

            total_keywords += count
            language_keyword_counts[language] += count

        except Exception:
            failed += 1
            raise

    assert processed == EXPECTED_TOTAL
    assert failed == 0
    assert total_keywords > 0

    print()
    print("=" * 60)
    print("KEYWORD EXTRACTION — REAL DATA VALIDATION")
    print("=" * 60)
    print(f"Total records      : {len(records)}")
    print(f"Processed records  : {processed}")
    print(f"Failed records     : {failed}")
    print(f"Total keywords     : {total_keywords}")
    print()
    print("Language distribution:")

    for language in ["en", "hi", "mr"]:
        print(
            f"  {language}: "
            f"{EXPECTED_LANGUAGES[language]} records, "
            f"{language_keyword_counts[language]} keywords"
        )

    print("=" * 60)