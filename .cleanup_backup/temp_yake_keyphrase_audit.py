import json
import random
from pathlib import Path
from yake import KeywordExtractor


DATA_PATH = Path("data/final/government_data_tokenized.jsonl")

SAMPLE_PER_LANGUAGE = 20
TOP_K = 10
SEED = 42

STOPWORDS = {
    "en": {
        "the", "a", "an", "to", "and", "for", "of", "in",
        "on", "is", "are", "was", "were", "with", "by",
        "from", "this", "that", "as"
    },
    "hi": {
        "और", "के", "की", "का", "को", "से", "में", "पर",
        "ने", "लिए", "यह", "एक", "जो", "या", "है", "हैं",
        "था", "थे", "कर", "करने", "तथा", "भी"
    },
    "mr": {
        "आणि", "च्या", "चे", "ची", "ने", "ला", "ली", "ले",
        "साठी", "मध्ये", "वर", "हा", "ही", "हे", "एक",
        "असे", "यांनी", "यांना", "यांच्या", "तसेच"
    },
}


def load_records():
    records_by_language = {
        "en": [],
        "hi": [],
        "mr": [],
    }

    with DATA_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            language = record.get("Detected_Language")

            if language in records_by_language:
                records_by_language[language].append(record)

    random.seed(SEED)

    sampled = {}

    for language, records in records_by_language.items():
        sampled[language] = random.sample(
            records,
            SAMPLE_PER_LANGUAGE
        )

    return sampled


def extract_phrases(text, language, n):
    extractor = KeywordExtractor(
        lan=language,
        n=n,
        top=TOP_K,
        dedup_lim=0.9,
        stopwords=STOPWORDS[language],
    )

    return extractor.extract_keywords(text)


def classify_phrase(phrase):
    phrase = phrase.strip()

    words = phrase.split()

    if len(words) < 2:
        return "SINGLE_WORD"

    lower = phrase.lower()

    generic_patterns = {
        "en": {
            "in", "of", "for", "with", "and", "the",
        },
        "hi": {
            "में", "के", "की", "का", "से", "ने", "और",
        },
        "mr": {
            "मध्ये", "च्या", "चे", "ची", "आणि", "ने",
        },
    }

    # Generic phrase containing obvious function words
    for values in generic_patterns.values():
        if any(word in phrase.split() for word in values):
            return "GRAMMATICAL_NOISE"

    # Common sentence-ending / punctuation fragments
    if any(char in phrase for char in "।,;:!?"):
        return "SENTENCE_FRAGMENT"

    # Person-name / entity-like phrases
    entity_indicators = [
        "श्री",
        "मंत्री",
        "प्रधानमंत्री",
        "राज्यपाल",
        "president",
        "minister",
        "prime minister",
        "governor",
    ]

    if any(indicator.lower() in lower for indicator in entity_indicators):
        return "ENTITY_LIKE"

    return "CANDIDATE"


def main():
    sampled = load_records()

    print("=" * 80)
    print("YAKE KEY PHRASE — 60 RECORD AUDIT")
    print("=" * 80)

    summary = {
        "en": {2: [], 3: []},
        "hi": {2: [], 3: []},
        "mr": {2: [], 3: []},
    }

    for language in ["en", "hi", "mr"]:
        print("\n" + "#" * 80)
        print(f"LANGUAGE: {language.upper()}")
        print("#" * 80)

        for index, record in enumerate(sampled[language], start=1):

            print("\n" + "-" * 80)
            print(f"{index}. ID: {record['ID']}")
            print(f"Title: {record['Title']}")

            for n in [2, 3]:

                results = extract_phrases(
                    record["Text"],
                    language,
                    n
                )

                print(f"\nYAKE n={n}")

                for phrase, score in results:

                    category = classify_phrase(phrase)

                    summary[language][n].append(category)

                    print(
                        f"  [{category:<18}] "
                        f"{phrase!r} -> {score:.4f}"
                    )

    print("\n")
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)

    for language in ["en", "hi", "mr"]:

        print(f"\n{language.upper()}")

        for n in [2, 3]:

            categories = summary[language][n]

            total = len(categories)

            counts = {}

            for category in categories:
                counts[category] = counts.get(category, 0) + 1

            print(f"\nn={n} | Total candidates: {total}")

            for category, count in sorted(
                counts.items(),
                key=lambda x: (-x[1], x[0])
            ):
                percentage = (count / total) * 100

                print(
                    f"  {category:<20} "
                    f"{count:>4} "
                    f"({percentage:>6.2f}%)"
                )


if __name__ == "__main__":
    main()