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


# Words that are especially likely to create
# phrase fragments when they occur at the beginning/end.
BOUNDARY_NOISE = {
    "en": {
        "the", "a", "an", "and", "or", "to", "of",
        "in", "on", "for", "with", "by", "from",
        "is", "are", "was", "were", "has", "have",
        "had", "will", "would", "can", "could",
        "who", "which", "that"
    },
    "hi": {
        "और", "के", "की", "का", "को", "से", "में", "पर",
        "ने", "लिए", "यह", "एक", "जो", "या", "है", "हैं",
        "था", "थे", "कर", "करने", "तथा", "भी",
        "उन्होंने", "चाहिए", "होगा", "होगी", "हैं"
    },
    "mr": {
        "आणि", "च्या", "चे", "ची", "ने", "ला", "ली", "ले",
        "साठी", "मध्ये", "वर", "हा", "ही", "हे", "एक",
        "असे", "यांनी", "यांना", "यांच्या", "तसेच",
        "आहे", "आहेत", "होते", "केले", "केली",
        "त्यांनी", "करण्यात", "यावेळी", "आले",
        "म्हणाले"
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


def words(phrase):
    return phrase.split()


def clean_word(word):
    return word.strip(PUNCTUATION).lower()


def boundary_noise(phrase, language):
    phrase_words = words(phrase)

    if not phrase_words:
        return False

    noise = BOUNDARY_NOISE[language]

    first = clean_word(phrase_words[0])
    last = clean_word(phrase_words[-1])

    return first in noise or last in noise


def sentence_fragment(phrase):
    # Sentence punctuation remaining inside phrase is a strong
    # indication that YAKE crossed a sentence boundary.
    return any(
        p in phrase
        for p in ["।", "॥", ".", "?", "!"]
    )


def valid_phrase(phrase, language):
    phrase = normalize_phrase(phrase)

    if not phrase:
        return False

    phrase_words = words(phrase)

    # Key phrase must contain >= 2 words.
    if len(phrase_words) < 2:
        return False

    # Remove obvious cross-sentence fragments.
    if sentence_fragment(phrase):
        return False

    # IMPORTANT:
    # Internal stopwords are allowed.
    # Only phrase-boundary noise is rejected.
    if boundary_noise(phrase, language):
        return False

    return True


def phrase_tokens(phrase):
    return {
        clean_word(word)
        for word in words(phrase)
        if clean_word(word)
    }


def remove_redundant_phrases(phrases):
    """
    Remove a phrase when it is completely contained
    inside a longer phrase.

    Example:
        University Grants
        University Grants Commission

    Keep the longer phrase.
    """

    unique = []

    for phrase in phrases:
        if phrase not in unique:
            unique.append(phrase)

    # Longer phrases first.
    unique.sort(
        key=lambda x: len(words(x)),
        reverse=True
    )

    kept = []

    for phrase in unique:
        phrase_set = phrase_tokens(phrase)

        redundant = False

        for existing in kept:
            existing_set = phrase_tokens(existing)

            if phrase_set < existing_set:
                redundant = True
                break

        if not redundant:
            kept.append(phrase)

    return kept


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
    print("YAKE KEY PHRASE QUALITY EXPERIMENT")
    print("=" * 80)
    print("60 records: EN=20 | HI=20 | MR=20")
    print()
    print("Strategy:")
    print("  1. YAKE n=2 + n=3")
    print("  2. punctuation cleanup")
    print("  3. sentence-fragment removal")
    print("  4. boundary-aware noise filtering")
    print("  5. internal stopwords allowed")
    print("  6. redundant shorter phrases removed")
    print()

    overall = {
        "combined": 0,
        "after_quality": 0,
        "after_redundancy": 0,
    }

    language_stats = {}

    for language in ["en", "hi", "mr"]:

        combined_total = 0
        quality_total = 0
        redundancy_total = 0

        for record in samples[language]:

            text = record["Text"]

            n2 = extract(text, language, 2)
            n3 = extract(text, language, 3)

            combined = []

            for phrase, score in n2 + n3:

                phrase = normalize_phrase(phrase)

                if phrase and phrase not in combined:
                    combined.append(phrase)

            quality = [
                phrase
                for phrase in combined
                if valid_phrase(phrase, language)
            ]

            final = remove_redundant_phrases(quality)

            combined_total += len(combined)
            quality_total += len(quality)
            redundancy_total += len(final)

        language_stats[language] = {
            "combined": combined_total,
            "quality": quality_total,
            "final": redundancy_total,
        }

        print("=" * 80)
        print(language.upper())
        print("=" * 80)
        print(f"Combined candidates : {combined_total}")
        print(f"After quality      : {quality_total}")
        print(f"After redundancy   : {redundancy_total}")

        if combined_total:
            reduction = (
                1 - redundancy_total / combined_total
            ) * 100
            print(f"Total reduction    : {reduction:.2f}%")

        overall["combined"] += combined_total
        overall["after_quality"] += quality_total
        overall["after_redundancy"] += redundancy_total

    print()
    print("=" * 80)
    print("OVERALL SUMMARY")
    print("=" * 80)

    print(
        f"Combined candidates : {overall['combined']}"
    )
    print(
        f"After quality       : {overall['after_quality']}"
    )
    print(
        f"After redundancy    : {overall['after_redundancy']}"
    )

    reduction = (
        1 -
        overall["after_redundancy"] /
        overall["combined"]
    ) * 100

    print(
        f"Total reduction     : {reduction:.2f}%"
    )

    print()
    print("=" * 80)
    print("IMPORTANT PHRASE CHECKS")
    print("=" * 80)

    checks = {
        "en": [
            "President of India",
            "University Grants Commission",
            "New Delhi",
        ],
        "hi": [
            "सीमा पार आतंकवाद",
            "जलवायु परिवर्तन मंत्री",
            "पर्यावरण मुआवजे",
        ],
        "mr": [
            "भारतीय राज्यघटनेचे शिल्पकार",
            "उत्कृष्टता केंद्र",
            "स्थानिक स्वराज्य",
        ],
    }

    for language, phrases in checks.items():

        print(f"\n{language.upper()}")

        for phrase in phrases:
            result = valid_phrase(
                phrase,
                language
            )

            print(
                f"{'KEEP' if result else 'REMOVE':7} | {phrase}"
            )

    print()
    print("=" * 80)
    print("REPRESENTATIVE FINAL OUTPUT")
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

            quality = [
                phrase
                for phrase in combined
                if valid_phrase(phrase, language)
            ]

            final = remove_redundant_phrases(quality)

            if len(final) >= 3:

                print("\n" + "-" * 80)
                print(f"Language: {language}")
                print(f"ID: {record['ID']}")

                for phrase in final[:10]:
                    print(f"  + {phrase}")

                shown += 1

                if shown >= 9:
                    break

        if shown >= 9:
            break


if __name__ == "__main__":
    main()