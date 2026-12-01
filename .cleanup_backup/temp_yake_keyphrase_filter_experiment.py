import json
import random
import re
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


# Clearly grammatical/function words that commonly create
# bad phrase boundaries in the audit.
PHRASE_NOISE = {
    "en": {
        "the", "a", "an", "and", "or", "to", "of", "in",
        "on", "for", "with", "by", "from", "is", "are",
        "was", "were", "has", "have", "had"
    },
    "hi": {
        "और", "के", "की", "का", "को", "से", "में", "पर",
        "ने", "लिए", "यह", "एक", "जो", "या", "है", "हैं",
        "था", "थे", "कर", "करने", "तथा", "भी",
        "उन्होंने", "चाहिए"
    },
    "mr": {
        "आणि", "च्या", "चे", "ची", "ने", "ला", "ली", "ले",
        "साठी", "मध्ये", "वर", "हा", "ही", "हे", "एक",
        "असे", "यांनी", "यांना", "यांच्या", "तसेच",
        "आहे", "केले", "सांगितले", "त्यांनी", "करण्यात",
        "आहेत", "होते", "यावेळी", "आले", "म्हणाले",
        "केली", "यांची", "दिली"
    },
}


PUNCTUATION = ".,!?;:'\"()[]{}<>।,॥:;!?\"'“”‘’"


def load_sample():
    records = {
        "en": [],
        "hi": [],
        "mr": [],
    }

    with DATA_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            language = record.get("Detected_Language")

            if language in records:
                records[language].append(record)

    random.seed(SEED)

    return {
        language: random.sample(
            items,
            SAMPLE_PER_LANGUAGE
        )
        for language, items in records.items()
    }


def normalize_phrase(phrase):
    phrase = phrase.strip()
    phrase = phrase.strip(PUNCTUATION)
    phrase = " ".join(phrase.split())
    return phrase


def get_words(phrase):
    return phrase.split()


def has_sentence_boundary(phrase):
    return any(
        punctuation in phrase
        for punctuation in ["।", "॥", ".", "?", "!"]
    )


def has_noise_word(phrase, language):
    words = get_words(phrase)

    noise = PHRASE_NOISE[language]

    return any(
        word.strip(PUNCTUATION).lower() in noise
        for word in words
    )


def valid_phrase(phrase, language):
    phrase = normalize_phrase(phrase)

    if not phrase:
        return False

    words = get_words(phrase)

    # Key Phrase must contain at least two words.
    if len(words) < 2:
        return False

    # Remove obvious sentence fragments.
    if has_sentence_boundary(phrase):
        return False

    # Remove phrases containing obvious grammatical/function words.
    if has_noise_word(phrase, language):
        return False

    return True


def extract(text, language, n):
    extractor = KeywordExtractor(
        lan=language,
        n=n,
        top=TOP_K,
        dedup_lim=0.9,
        stopwords=STOPWORDS[language],
    )

    return extractor.extract_keywords(text)


def main():
    samples = load_sample()

    print("=" * 80)
    print("YAKE KEY PHRASE FILTERING EXPERIMENT")
    print("=" * 80)
    print("Sample: 60 records")
    print("EN=20 | HI=20 | MR=20")
    print()

    overall = {
        "n2_raw": 0,
        "n3_raw": 0,
        "combined_raw": 0,
        "filtered": 0,
    }

    language_stats = {}

    for language in ["en", "hi", "mr"]:

        stats = {
            "n2_raw": 0,
            "n3_raw": 0,
            "combined_raw": 0,
            "filtered": 0,
        }

        print("\n" + "#" * 80)
        print(f"LANGUAGE: {language.upper()}")
        print("#" * 80)

        for record in samples[language]:

            text = record["Text"]

            n2 = extract(text, language, 2)
            n3 = extract(text, language, 3)

            n2_phrases = [
                normalize_phrase(phrase)
                for phrase, score in n2
            ]

            n3_phrases = [
                normalize_phrase(phrase)
                for phrase, score in n3
            ]

            combined = []

            for phrase in n2_phrases + n3_phrases:
                if phrase and phrase not in combined:
                    combined.append(phrase)

            filtered = [
                phrase
                for phrase in combined
                if valid_phrase(phrase, language)
            ]

            stats["n2_raw"] += len(n2_phrases)
            stats["n3_raw"] += len(n3_phrases)
            stats["combined_raw"] += len(combined)
            stats["filtered"] += len(filtered)

        language_stats[language] = stats

        print(
            f"n=2 raw candidates : {stats['n2_raw']}"
        )
        print(
            f"n=3 raw candidates : {stats['n3_raw']}"
        )
        print(
            f"Combined unique    : {stats['combined_raw']}"
        )
        print(
            f"After filtering    : {stats['filtered']}"
        )

    for language, stats in language_stats.items():
        for key in overall:
            overall[key] += stats[key]

    print("\n")
    print("=" * 80)
    print("OVERALL SUMMARY")
    print("=" * 80)

    print(
        f"n=2 raw candidates : {overall['n2_raw']}"
    )
    print(
        f"n=3 raw candidates : {overall['n3_raw']}"
    )
    print(
        f"Combined unique    : {overall['combined_raw']}"
    )
    print(
        f"After filtering    : {overall['filtered']}"
    )

    reduction = (
        1 -
        overall["filtered"] /
        overall["combined_raw"]
    ) * 100

    print(
        f"Filtering reduction: {reduction:.2f}%"
    )

    print("\n")
    print("=" * 80)
    print("REPRESENTATIVE FILTERING EXAMPLES")
    print("=" * 80)

    shown = 0

    for language in ["en", "hi", "mr"]:

        for record in samples[language]:

            n2 = extract(
                record["Text"],
                language,
                2
            )

            n3 = extract(
                record["Text"],
                language,
                3
            )

            combined = []

            for phrase, score in n2 + n3:

                phrase = normalize_phrase(phrase)

                if phrase and phrase not in combined:
                    combined.append(phrase)

            removed = [
                phrase
                for phrase in combined
                if not valid_phrase(phrase, language)
            ]

            kept = [
                phrase
                for phrase in combined
                if valid_phrase(phrase, language)
            ]

            if removed:

                print("\n" + "-" * 80)
                print(f"Language: {language}")
                print(f"ID: {record['ID']}")

                print("\nKEPT:")
                for phrase in kept[:10]:
                    print(f"  + {phrase}")

                print("\nREMOVED:")
                for phrase in removed[:10]:
                    print(f"  - {phrase}")

                shown += 1

                if shown >= 6:
                    break

        if shown >= 6:
            break


if __name__ == "__main__":
    main()