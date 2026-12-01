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
        "उन्होंने", "चाहिए", "होगा", "होगी"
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


def clean_word(word):
    return word.strip(PUNCTUATION).lower()


def boundary_noise(phrase, language):
    words = phrase.split()

    if not words:
        return True

    noise = BOUNDARY_NOISE[language]

    first = clean_word(words[0])
    last = clean_word(words[-1])

    return first in noise or last in noise


def sentence_fragment(phrase):
    return any(
        p in phrase
        for p in ["।", "॥", ".", "?", "!"]
    )


def valid_phrase(phrase, language):
    phrase = normalize_phrase(phrase)

    if not phrase:
        return False

    if len(phrase.split()) < 2:
        return False

    if sentence_fragment(phrase):
        return False

    if boundary_noise(phrase, language):
        return False

    return True


def phrase_tokens(phrase):
    return {
        clean_word(word)
        for word in phrase.split()
        if clean_word(word)
    }


def remove_redundant_phrases(phrases):
    unique = []

    for phrase in phrases:
        if phrase not in unique:
            unique.append(phrase)

    unique.sort(
        key=lambda x: len(x.split()),
        reverse=True
    )

    kept = []

    for phrase in unique:

        current = phrase_tokens(phrase)

        redundant = False

        for existing in kept:

            existing_tokens = phrase_tokens(existing)

            if current < existing_tokens:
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


def get_final_phrases(text, language):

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

    return remove_redundant_phrases(quality)


def main():

    samples = load_sample()

    output_path = Path("temp_keyphrase_semantic_audit.txt")

    category_counts = {
        "USEFUL": 0,
        "GENERIC": 0,
        "GRAMMATICAL": 0,
        "ENTITY_LIKE": 0,
        "FRAGMENT": 0,
    }

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as out:

        out.write(
            "KEY PHRASE SEMANTIC AUDIT\n"
        )
        out.write(
            "60 records | EN=20 | HI=20 | MR=20\n\n"
        )

        for language in ["en", "hi", "mr"]:

            out.write(
                "\n" + "=" * 80 + "\n"
            )
            out.write(
                f"LANGUAGE: {language.upper()}\n"
            )
            out.write(
                "=" * 80 + "\n"
            )

            for record in samples[language]:

                phrases = get_final_phrases(
                    record["Text"],
                    language
                )

                out.write(
                    "\n" + "-" * 80 + "\n"
                )
                out.write(
                    f"ID: {record['ID']}\n"
                )
                out.write(
                    f"TITLE: {record.get('Title', '')}\n"
                )

                out.write(
                    "\nTEXT:\n"
                )
                out.write(
                    record["Text"][:500]
                )
                out.write("\n")

                out.write(
                    "\nFINAL CANDIDATES:\n"
                )

                for index, phrase in enumerate(
                    phrases,
                    start=1
                ):

                    out.write(
                        f"{index:02d}. {phrase}\n"
                    )

                out.write(
                    "\nMANUAL CATEGORY:\n"
                )

                out.write(
                    "For each phrase manually mark one:\n"
                )
                out.write(
                    "  USEFUL / GENERIC / GRAMMATICAL / "
                    "ENTITY_LIKE / FRAGMENT\n"
                )

                out.write(
                    "Example:\n"
                )

                if phrases:
                    out.write(
                        f"  {phrases[0]} -> USEFUL\n"
                    )

        out.write(
            "\n\n" + "=" * 80 + "\n"
        )
        out.write(
            "MANUAL AUDIT SUMMARY\n"
        )
        out.write(
            "=" * 80 + "\n"
        )

        out.write(
            "\nFill after manual review:\n"
        )

        for category in category_counts:
            out.write(
                f"{category}: ____\n"
            )

    print("=" * 80)
    print("SEMANTIC AUDIT FILE CREATED")
    print("=" * 80)
    print(output_path)
    print()
    print(
        "Open the file and manually classify the candidates."
    )


if __name__ == "__main__":
    main()