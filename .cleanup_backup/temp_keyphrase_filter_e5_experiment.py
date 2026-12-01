import json
import random
from pathlib import Path

import numpy as np
from yake import KeywordExtractor
from sentence_transformers import SentenceTransformer


DATA_PATH = Path("data/final/government_data_tokenized.jsonl")
MODEL_NAME = "intfloat/multilingual-e5-base"

SAMPLE_PER_LANGUAGE = 20
YAKE_TOP = 10
FINAL_TOP = 5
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

PUNCTUATION = ".,!?;:'\"()[]{}<>।,॥:;!?\"'“”‘’"


# Conservative quality filters.
ENGLISH_BAD_ENDINGS = {
    "must", "should", "will", "would",
    "can", "could", "may", "might",
    "has", "have", "had",
    "said", "says",
}

ENGLISH_BAD_STARTS = {
    "will", "would", "can", "could",
    "should", "must", "has", "have",
}

ENGLISH_TEMPORAL = {
    "today", "yesterday",
}

HINDI_BAD_ENDINGS = {
    "कहा", "कहा है", "किया", "किया है",
    "करते हुए", "रहा है", "रही है", "रहे हैं",
    "दिया", "दिया है", "दी", "दीं",
}

HINDI_TEMPORAL = {
    "आज", "कल",
}

MARATHI_BAD_ENDINGS = {
    "आहे", "आहेत", "होते", "केले",
    "केली", "सांगितले", "करण्यात",
    "यांनी", "यांना",
}

MARATHI_TEMPORAL = {
    "आज", "काल",
}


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
        lang: random.sample(records[lang], SAMPLE_PER_LANGUAGE)
        for lang in records
    }


def normalize_phrase(phrase):
    phrase = phrase.strip()
    phrase = phrase.strip(PUNCTUATION)
    phrase = " ".join(phrase.split())
    return phrase


def has_sentence_fragment(phrase):
    return any(
        mark in phrase
        for mark in ["।", "॥", ".", "?", "!"]
    )


def quality_filter(phrase, language):
    phrase = normalize_phrase(phrase)

    if not phrase:
        return False, "EMPTY"

    # Key phrase must contain at least two words.
    if len(phrase.split()) < 2:
        return False, "SINGLE_WORD"

    if has_sentence_fragment(phrase):
        return False, "SENTENCE_FRAGMENT"

    words = phrase.split()

    if language == "en":

        lower_words = [word.lower() for word in words]

        # Temporal metadata at either boundary.
        if (
            lower_words[0] in ENGLISH_TEMPORAL
            or lower_words[-1] in ENGLISH_TEMPORAL
        ):
            return False, "TEMPORAL"

        # Obvious auxiliary/verb fragments.
        if lower_words[0] in ENGLISH_BAD_STARTS:
            return False, "AUXILIARY_START"

        if lower_words[-1] in ENGLISH_BAD_ENDINGS:
            return False, "AUXILIARY_END"

    elif language == "hi":

        if (
            words[0] in HINDI_TEMPORAL
            or words[-1] in HINDI_TEMPORAL
        ):
            return False, "TEMPORAL"

        # Check complete phrase endings first.
        for ending in sorted(
            HINDI_BAD_ENDINGS,
            key=len,
            reverse=True,
        ):
            if phrase.endswith(ending):
                return False, "GRAMMATICAL_END"

    elif language == "mr":

        if (
            words[0] in MARATHI_TEMPORAL
            or words[-1] in MARATHI_TEMPORAL
        ):
            return False, "TEMPORAL"

        for ending in sorted(
            MARATHI_BAD_ENDINGS,
            key=len,
            reverse=True,
        ):
            if phrase.endswith(ending):
                return False, "GRAMMATICAL_END"

    return True, "KEEP"


def generate_candidates(text, language):
    candidates = []

    for n in [2, 3]:

        extractor = KeywordExtractor(
            lan=language,
            n=n,
            top=YAKE_TOP,
            dedup_lim=0.9,
            stopwords=STOPWORDS[language],
        )

        results = extractor.extract_keywords(text)

        for phrase, score in results:

            phrase = normalize_phrase(phrase)

            if phrase and phrase not in candidates:
                candidates.append(phrase)

    return candidates


def encode_e5(model, texts, prefix):
    return model.encode(
        [prefix + text for text in texts],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )


def rank_with_e5(model, text, candidates):

    if not candidates:
        return []

    document_embedding = encode_e5(
        model,
        [text],
        "query: ",
    )[0]

    phrase_embeddings = encode_e5(
        model,
        candidates,
        "passage: ",
    )

    similarities = np.dot(
        phrase_embeddings,
        document_embedding,
    )

    ranked = sorted(
        zip(candidates, similarities),
        key=lambda item: item[1],
        reverse=True,
    )

    return ranked


def main():

    print("=" * 80)
    print("KEY PHRASE FILTER + E5 EXPERIMENT")
    print("=" * 80)

    print(f"Model: {MODEL_NAME}")
    print("Sample: 60 records")
    print("EN=20 | HI=20 | MR=20")
    print()

    print("Loading Multilingual-E5...")
    model = SentenceTransformer(MODEL_NAME)

    samples = load_sample()

    result_file = Path(
        "temp_keyphrase_filter_e5_results.txt"
    )

    stats = {
        "en": {
            "records": 0,
            "before": 0,
            "after": 0,
            "removed": 0,
        },
        "hi": {
            "records": 0,
            "before": 0,
            "after": 0,
            "removed": 0,
        },
        "mr": {
            "records": 0,
            "before": 0,
            "after": 0,
            "removed": 0,
        },
    }

    with result_file.open(
        "w",
        encoding="utf-8",
    ) as out:

        for language in ["en", "hi", "mr"]:

            print("\n" + "#" * 80)
            print(f"LANGUAGE: {language.upper()}")
            print("#" * 80)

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

                text = record["Text"]

                candidates = generate_candidates(
                    text,
                    language,
                )

                filtered = []
                removed = []

                for candidate in candidates:

                    keep, reason = quality_filter(
                        candidate,
                        language,
                    )

                    if keep:
                        filtered.append(candidate)
                    else:
                        removed.append(
                            (candidate, reason)
                        )

                ranked = rank_with_e5(
                    model,
                    text,
                    filtered,
                )

                stats[language]["records"] += 1
                stats[language]["before"] += len(candidates)
                stats[language]["after"] += len(filtered)
                stats[language]["removed"] += len(removed)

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
                    "\nREMOVED CANDIDATES:\n"
                )

                if removed:
                    for phrase, reason in removed:
                        out.write(
                            f"  - [{reason}] {phrase}\n"
                        )
                else:
                    out.write("  None\n")

                out.write(
                    "\nFILTERED CANDIDATES:\n"
                )

                for phrase in filtered:
                    out.write(
                        f"  - {phrase}\n"
                    )

                out.write(
                    "\nE5 TOP RANKING:\n"
                )

                for phrase, score in ranked[:FINAL_TOP]:
                    out.write(
                        f"  {score:.4f} | {phrase}\n"
                    )

    print("\n")
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)

    total_before = 0
    total_after = 0
    total_removed = 0

    for language in ["en", "hi", "mr"]:

        before = stats[language]["before"]
        after = stats[language]["after"]
        removed = stats[language]["removed"]

        total_before += before
        total_after += after
        total_removed += removed

        percentage = (
            removed / before * 100
            if before
            else 0
        )

        print(
            f"{language.upper()} : "
            f"{before} before | "
            f"{after} after | "
            f"{removed} removed "
            f"({percentage:.2f}%)"
        )

    percentage = (
        total_removed / total_before * 100
        if total_before
        else 0
    )

    print("-" * 80)

    print(
        f"TOTAL : "
        f"{total_before} before | "
        f"{total_after} after | "
        f"{total_removed} removed "
        f"({percentage:.2f}%)"
    )

    print("\nResult file:")
    print(result_file)


if __name__ == "__main__":
    main()