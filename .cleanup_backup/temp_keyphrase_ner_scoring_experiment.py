"""
Temporary experiment:
YAKE -> Basic Quality Filter -> E5
vs
YAKE -> Basic Quality Filter -> E5 + NER Bonus

NER is used only as a ranking signal.
It does NOT override the quality filter.

This is an experiment only.
"""

import json
import random
import re
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer
from yake import KeywordExtractor

from src.nlp.ner import extract_entities


# ============================================================
# CONFIG
# ============================================================

DATA_PATH = Path(
    "data/final/government_data_tokenized.jsonl"
)

OUTPUT_PATH = Path(
    "temp_keyphrase_ner_scoring_results.txt"
)

MODEL_NAME = "intfloat/multilingual-e5-base"

RANDOM_SEED = 42
SAMPLE_PER_LANGUAGE = 20

YAKE_TOP = 10
YAKE_DEDUP_LIMIT = 0.9

E5_TOP_K = 5

# NER bonus used only for ranking.
NER_BONUS = 0.025


# ============================================================
# STOPWORDS
# ============================================================

STOPWORDS = {
    "en": {
        "the", "a", "an", "to", "and", "for", "of", "in", "on",
        "is", "are", "was", "were", "with", "by", "from",
        "this", "that", "as"
    },

    "hi": {
        "और", "के", "की", "का", "को", "से", "में", "पर", "ने",
        "लिए", "यह", "एक", "जो", "या", "है", "हैं", "था", "थे",
        "कर", "करने", "तथा", "भी"
    },

    "mr": {
        "आणि", "च्या", "चे", "ची", "ने", "ला", "ली", "ले",
        "साठी", "मध्ये", "वर", "हा", "ही", "हे", "एक", "असे",
        "यांनी", "यांना", "यांच्या", "तसेच"
    },
}


# ============================================================
# BASIC QUALITY FILTER CONFIG
# ============================================================

EN_TEMPORAL = {
    "today",
    "yesterday",
}

EN_BAD_STARTS = {
    "will",
    "would",
    "can",
    "could",
    "should",
    "must",
    "has",
    "have",
    "had",
}

EN_BAD_ENDS = {
    "must",
    "should",
    "will",
    "would",
    "can",
    "could",
    "may",
    "might",
    "has",
    "have",
    "had",
    "said",
    "says",
}

HI_TEMPORAL = {
    "आज",
    "कल",
}

HI_BAD_ENDS = {
    "कहा",
    "कहा है",
    "किया",
    "किया है",
    "करते हुए",
    "रहा है",
    "रही है",
    "रहे हैं",
    "दिया",
    "दिया है",
    "दी",
    "दीं",
}

MR_TEMPORAL = {
    "आज",
    "काल",
}

MR_BAD_ENDS = {
    "आहे",
    "आहेत",
    "होते",
    "केले",
    "केली",
    "सांगितले",
    "करण्यात",
    "यांनी",
    "यांना",
}


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_phrase(phrase: str) -> str:

    phrase = phrase.strip()

    phrase = phrase.strip(
        ".,!?;:'\"()[]{}<>।,॥:;!?\"'“”‘’"
    )

    phrase = re.sub(
        r"\s+",
        " ",
        phrase
    )

    return phrase.strip()


def word_count(phrase: str) -> int:
    return len(phrase.split())


def contains_sentence_boundary(phrase: str) -> bool:
    return bool(
        re.search(
            r"[.!?।॥]",
            phrase
        )
    )


# ============================================================
# QUALITY FILTER
# ============================================================

def has_temporal_noise(
    phrase: str,
    language: str
) -> bool:

    words = phrase.lower().split()

    if language == "en":
        return any(
            word in EN_TEMPORAL
            for word in words
        )

    if language == "hi":
        return any(
            word in HI_TEMPORAL
            for word in words
        )

    if language == "mr":
        return any(
            word in MR_TEMPORAL
            for word in words
        )

    return False


def bad_start(
    phrase: str,
    language: str
) -> bool:

    words = phrase.lower().split()

    if not words:
        return True

    if language == "en":
        return words[0] in EN_BAD_STARTS

    return False


def bad_ending(
    phrase: str,
    language: str
) -> bool:

    phrase_lower = phrase.lower().strip()

    if language == "en":

        words = phrase_lower.split()

        if not words:
            return True

        return words[-1] in EN_BAD_ENDS

    if language == "hi":

        return any(
            phrase_lower.endswith(pattern)
            for pattern in HI_BAD_ENDS
        )

    if language == "mr":

        return any(
            phrase_lower.endswith(pattern)
            for pattern in MR_BAD_ENDS
        )

    return False


def is_quality_phrase(
    phrase: str,
    language: str
) -> bool:

    phrase = normalize_phrase(phrase)

    if not phrase:
        return False

    # Key phrase should contain at least two words.
    if word_count(phrase) < 2:
        return False

    # Remove obvious sentence fragments.
    if contains_sentence_boundary(phrase):
        return False

    # Remove temporal noise.
    if has_temporal_noise(
        phrase,
        language
    ):
        return False

    # Remove English modal/auxiliary starts.
    if bad_start(
        phrase,
        language
    ):
        return False

    # Remove grammatical endings.
    if bad_ending(
        phrase,
        language
    ):
        return False

    return True


# ============================================================
# YAKE CANDIDATES
# ============================================================

def get_yake_candidates(
    text: str,
    language: str
):

    candidates = []

    for ngram_size in (2, 3):

        extractor = KeywordExtractor(
            lan=language,
            n=ngram_size,
            dedup_lim=YAKE_DEDUP_LIMIT,
            top=YAKE_TOP,
            stopwords=STOPWORDS[language],
        )

        results = extractor.extract_keywords(text)

        for phrase, score in results:

            phrase = normalize_phrase(
                phrase
            )

            if not phrase:
                continue

            candidates.append(
                {
                    "phrase": phrase,
                    "yake_score": float(score),
                    "ngram": ngram_size,
                }
            )

    # Exact duplicate removal.
    unique = {}

    for item in candidates:

        key = item["phrase"].casefold()

        if key not in unique:
            unique[key] = item

        elif (
            item["yake_score"]
            < unique[key]["yake_score"]
        ):
            unique[key] = item

    return list(unique.values())


# ============================================================
# REDUNDANCY
# ============================================================

def remove_redundant_shorter_phrases(
    candidates
):

    sorted_items = sorted(
        candidates,
        key=lambda item: len(
            item["phrase"].split()
        ),
        reverse=True,
    )

    kept = []

    for item in sorted_items:

        phrase = item["phrase"].casefold()

        redundant = False

        for existing in kept:

            existing_phrase = (
                existing["phrase"]
                .casefold()
            )

            if (
                len(phrase.split())
                < len(existing_phrase.split())
                and phrase in existing_phrase
            ):
                redundant = True
                break

        if not redundant:
            kept.append(item)

    return kept


# ============================================================
# NER
# ============================================================

def get_ner_entities(
    text: str,
    language: str
):

    try:

        result = extract_entities(
            text=text,
            language=language
        )

    except Exception as exc:

        print(
            f"[WARNING] NER failed: {exc}"
        )

        return set()

    entities = set()

    for entity in result.get(
        "entities",
        []
    ):

        entity_text = normalize_phrase(
            entity.get(
                "text",
                ""
            )
        )

        if entity_text:
            entities.add(
                entity_text.casefold()
            )

    return entities


def has_ner_overlap(
    phrase: str,
    entity_texts: set[str]
) -> bool:

    phrase_lower = phrase.casefold()

    phrase_tokens = set(
        phrase_lower.split()
    )

    for entity in entity_texts:

        entity_tokens = set(
            entity.split()
        )

        if not entity_tokens:
            continue

        # Exact entity match.
        if phrase_lower == entity:
            return True

        # Full entity contained in phrase.
        if entity in phrase_lower:
            return True

        # Require at least two shared tokens
        # for multi-word entities.
        if (
            len(entity_tokens) >= 2
            and len(
                phrase_tokens & entity_tokens
            ) >= 2
        ):
            return True

    return False


# ============================================================
# E5 MODEL
# ============================================================

def load_model():

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"Loading {MODEL_NAME}"
    )

    print(
        f"Device: {device}"
    )

    return SentenceTransformer(
        MODEL_NAME,
        device=device
    )


def e5_scores(
    model,
    text: str,
    candidates
):

    if not candidates:
        return []

    query = f"query: {text}"

    passages = [
        f"passage: {item['phrase']}"
        for item in candidates
    ]

    query_embedding = model.encode(
        query,
        normalize_embeddings=True,
        convert_to_tensor=True,
    )

    passage_embeddings = model.encode(
        passages,
        normalize_embeddings=True,
        convert_to_tensor=True,
    )

    scores = torch.matmul(
        passage_embeddings,
        query_embedding
    )

    results = []

    for index, item in enumerate(
        candidates
    ):

        item = dict(item)

        item["e5_score"] = float(
            scores[index].item()
        )

        results.append(item)

    return results


# ============================================================
# RANKING
# ============================================================

def rank_by_e5(
    scored_candidates
):

    return sorted(
        scored_candidates,
        key=lambda item: item["e5_score"],
        reverse=True,
    )


def rank_by_e5_ner(
    scored_candidates
):

    ranked = []

    for item in scored_candidates:

        item = dict(item)

        bonus = (
            NER_BONUS
            if item.get("ner_overlap")
            else 0.0
        )

        item["ner_bonus"] = bonus

        item["combined_score"] = (
            item["e5_score"]
            + bonus
        )

        ranked.append(item)

    return sorted(
        ranked,
        key=lambda item: item["combined_score"],
        reverse=True,
    )


# ============================================================
# DATASET
# ============================================================

def load_records():

    records = []

    with DATA_PATH.open(
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            line = line.strip()

            if line:
                records.append(
                    json.loads(line)
                )

    return records


def sample_records(records):

    grouped = {
        "en": [],
        "hi": [],
        "mr": [],
    }

    for record in records:

        language = record.get(
            "Detected_Language",
            record.get("Language")
        )

        if language in grouped:
            grouped[language].append(
                record
            )

    rng = random.Random(
        RANDOM_SEED
    )

    sampled = []

    for language in (
        "en",
        "hi",
        "mr"
    ):

        sampled.extend(
            rng.sample(
                grouped[language],
                SAMPLE_PER_LANGUAGE
            )
        )

    return sampled


# ============================================================
# FORMAT
# ============================================================

def format_item(
    rank,
    item,
    use_combined=False
):

    if use_combined:

        return (
            f"{rank}. "
            f"{item['phrase']} "
            f"| YAKE={item['yake_score']:.4f} "
            f"| E5={item['e5_score']:.4f} "
            f"| NER={item['ner_bonus']:.3f} "
            f"| FINAL={item['combined_score']:.4f}"
        )

    return (
        f"{rank}. "
        f"{item['phrase']} "
        f"| YAKE={item['yake_score']:.4f} "
        f"| E5={item['e5_score']:.4f}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("KEY PHRASE NER SCORING EXPERIMENT")
    print("=" * 80)

    records = load_records()

    print(
        f"Total dataset records: {len(records)}"
    )

    sampled = sample_records(
        records
    )

    print(
        "Sample: 20 EN + 20 HI + 20 MR"
    )

    model = load_model()

    output = []

    output.append(
        "KEY PHRASE NER SCORING EXPERIMENT"
    )
    output.append("=" * 80)
    output.append(
        "Pipeline A: YAKE -> Basic Filter -> E5"
    )
    output.append(
        "Pipeline B: YAKE -> Basic Filter -> E5 + NER bonus"
    )
    output.append(
        f"NER bonus = {NER_BONUS}"
    )
    output.append("")

    stats = {
        "en": {
            "records": 0,
            "candidates": 0,
            "ner_overlap": 0,
        },
        "hi": {
            "records": 0,
            "candidates": 0,
            "ner_overlap": 0,
        },
        "mr": {
            "records": 0,
            "candidates": 0,
            "ner_overlap": 0,
        },
    }

    for number, record in enumerate(
        sampled,
        start=1
    ):

        text = record.get(
            "Text",
            ""
        ).strip()

        language = record.get(
            "Detected_Language",
            record.get("Language")
        )

        record_id = record.get(
            "ID",
            f"record_{number}"
        )

        if not text:
            continue

        if language not in {
            "en",
            "hi",
            "mr"
        }:
            continue

        stats[language]["records"] += 1

        print(
            f"\n[{number}/60] "
            f"{language.upper()} | "
            f"{record_id}"
        )

        # ----------------------------------------------------
        # YAKE
        # ----------------------------------------------------

        candidates = get_yake_candidates(
            text,
            language
        )

        # ----------------------------------------------------
        # BASIC QUALITY FILTER
        # ----------------------------------------------------

        candidates = [
            item
            for item in candidates
            if is_quality_phrase(
                item["phrase"],
                language
            )
        ]

        candidates = (
            remove_redundant_shorter_phrases(
                candidates
            )
        )

        # ----------------------------------------------------
        # NER INFORMATION
        # ----------------------------------------------------

        entity_texts = get_ner_entities(
            text,
            language
        )

        # NER does NOT remove or add candidates.
        # It only provides a ranking signal.

        for item in candidates:

            item["ner_overlap"] = (
                has_ner_overlap(
                    item["phrase"],
                    entity_texts
                )
            )

        stats[language]["candidates"] += len(
            candidates
        )

        stats[language]["ner_overlap"] += sum(
            1
            for item in candidates
            if item["ner_overlap"]
        )

        # ----------------------------------------------------
        # E5
        # ----------------------------------------------------

        scored = e5_scores(
            model,
            text,
            candidates
        )

        ranked_a = rank_by_e5(
            scored
        )

        ranked_b = rank_by_e5_ner(
            scored
        )

        # ----------------------------------------------------
        # CONSOLE
        # ----------------------------------------------------

        print(
            f"Candidates: {len(candidates)}"
        )

        print(
            f"NER entities: {len(entity_texts)}"
        )

        print(
            "NER-overlap candidates: "
            f"{sum(item['ner_overlap'] for item in candidates)}"
        )

        print(
            "\n--- A: E5 ONLY ---"
        )

        for rank, item in enumerate(
            ranked_a[:E5_TOP_K],
            start=1
        ):

            print(
                format_item(
                    rank,
                    item
                )
            )

        print(
            "\n--- B: E5 + NER BONUS ---"
        )

        for rank, item in enumerate(
            ranked_b[:E5_TOP_K],
            start=1
        ):

            print(
                format_item(
                    rank,
                    item,
                    use_combined=True
                )
            )

        # ----------------------------------------------------
        # SAVE
        # ----------------------------------------------------

        output.append("")
        output.append("=" * 80)
        output.append(
            f"RECORD {number} | "
            f"{language.upper()} | "
            f"{record_id}"
        )
        output.append(
            f"TEXT: {text}"
        )

        output.append("")
        output.append(
            "--- NER ENTITIES ---"
        )

        if entity_texts:

            for entity in sorted(
                entity_texts
            ):
                output.append(
                    f"- {entity}"
                )

        else:
            output.append(
                "- None"
            )

        output.append("")
        output.append(
            "--- A: E5 ONLY ---"
        )

        for rank, item in enumerate(
            ranked_a[:E5_TOP_K],
            start=1
        ):

            output.append(
                format_item(
                    rank,
                    item
                )
            )

        output.append("")
        output.append(
            "--- B: E5 + NER BONUS ---"
        )

        for rank, item in enumerate(
            ranked_b[:E5_TOP_K],
            start=1
        ):

            output.append(
                format_item(
                    rank,
                    item,
                    use_combined=True
                )
            )

    # ========================================================
    # SUMMARY
    # ========================================================

    output.append("")
    output.append("")
    output.append("=" * 80)
    output.append(
        "EXPERIMENT SUMMARY"
    )
    output.append("=" * 80)

    total_candidates = 0
    total_overlap = 0

    for language in (
        "en",
        "hi",
        "mr"
    ):

        data = stats[language]

        total_candidates += (
            data["candidates"]
        )

        total_overlap += (
            data["ner_overlap"]
        )

        output.append(
            f"{language.upper()} : "
            f"{data['records']} records | "
            f"{data['candidates']} candidates | "
            f"{data['ner_overlap']} NER-overlap"
        )

    output.append("")
    output.append(
        f"TOTAL candidates: "
        f"{total_candidates}"
    )

    output.append(
        f"TOTAL NER-overlap: "
        f"{total_overlap}"
    )

    output.append("")
    output.append(
        "NER is used only as a ranking signal."
    )
    output.append(
        "NER does not override the quality filter."
    )
    output.append(
        "This experiment is not a keyphrase accuracy benchmark."
    )

    OUTPUT_PATH.write_text(
        "\n".join(output),
        encoding="utf-8"
    )

    print("")
    print("=" * 80)
    print("EXPERIMENT COMPLETE")
    print("=" * 80)

    print(
        f"Results saved to: {OUTPUT_PATH}"
    )

    for language in (
        "en",
        "hi",
        "mr"
    ):

        data = stats[language]

        print(
            f"{language.upper()} : "
            f"{data['records']} records | "
            f"{data['candidates']} candidates | "
            f"{data['ner_overlap']} NER-overlap"
        )

    print(
        f"TOTAL candidates: "
        f"{total_candidates}"
    )

    print(
        f"TOTAL NER-overlap: "
        f"{total_overlap}"
    )


if __name__ == "__main__":
    main()