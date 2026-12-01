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
    return " ".join(phrase.split())


def valid_phrase(phrase):
    phrase = normalize_phrase(phrase)

    if not phrase:
        return False

    # Key Phrase must be multi-word.
    if len(phrase.split()) < 2:
        return False

    # Remove obvious sentence-boundary fragments.
    if any(p in phrase for p in ["।", "॥", ".", "?", "!"]):
        return False

    return True


def yake_candidates(text, language):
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

        for phrase, yake_score in results:

            phrase = normalize_phrase(phrase)

            if not valid_phrase(phrase):
                continue

            if phrase not in candidates:
                candidates.append(phrase)

    return candidates


def e5_encode(model, texts, is_query=False):
    prefix = "query: " if is_query else "passage: "

    encoded = model.encode(
        [prefix + text for text in texts],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    return encoded


def rank_with_e5(model, text, candidates):

    if not candidates:
        return []

    document_embedding = e5_encode(
        model,
        [text],
        is_query=True,
    )[0]

    phrase_embeddings = e5_encode(
        model,
        candidates,
        is_query=False,
    )

    similarities = np.dot(
        phrase_embeddings,
        document_embedding,
    )

    ranked = sorted(
        zip(candidates, similarities),
        key=lambda x: x[1],
        reverse=True,
    )

    return ranked


def main():

    print("=" * 80)
    print("YAKE vs MULTILINGUAL-E5 KEY PHRASE EXPERIMENT")
    print("=" * 80)

    print(f"Model: {MODEL_NAME}")
    print("Sample: 60 records")
    print("EN=20 | HI=20 | MR=20")
    print()

    print("Loading Multilingual-E5...")
    model = SentenceTransformer(MODEL_NAME)

    samples = load_sample()

    stats = {
        "en": {"records": 0, "candidates": 0},
        "hi": {"records": 0, "candidates": 0},
        "mr": {"records": 0, "candidates": 0},
    }

    comparison_path = Path(
        "temp_yake_vs_e5_keyphrase_results.txt"
    )

    with comparison_path.open(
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

                candidates = yake_candidates(
                    text,
                    language,
                )

                ranked = rank_with_e5(
                    model,
                    text,
                    candidates,
                )

                stats[language]["records"] += 1
                stats[language]["candidates"] += len(candidates)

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
                    "\nYAKE CANDIDATES:\n"
                )

                for phrase in candidates:
                    out.write(
                        f"  - {phrase}\n"
                    )

                out.write(
                    "\nE5 RANKING:\n"
                )

                for phrase, score in ranked[:FINAL_TOP]:
                    out.write(
                        f"  {score:.4f} | {phrase}\n"
                    )

                out.write(
                    "\n"
                )

    print("\n")
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)

    total_candidates = 0

    for language in ["en", "hi", "mr"]:

        records = stats[language]["records"]
        candidates = stats[language]["candidates"]

        total_candidates += candidates

        avg = candidates / records if records else 0

        print(
            f"{language.upper()} : "
            f"{records} records | "
            f"{candidates} candidates | "
            f"{avg:.2f} candidates/record"
        )

    print(
        f"\nTotal candidates generated: {total_candidates}"
    )

    print("\n")
    print("=" * 80)
    print("RESULT FILE")
    print("=" * 80)
    print(comparison_path)

    print("\nOpen the result file and inspect:")
    print("YAKE CANDIDATES vs E5 RANKING")


if __name__ == "__main__":
    main()