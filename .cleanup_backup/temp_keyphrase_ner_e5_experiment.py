"""
Temporary experiment:
YAKE -> Basic Filter -> E5
vs
YAKE -> Basic Filter -> NER-aware Protection -> E5

Purpose:
Check whether NER-aware protection preserves valid entity-like
key phrases without allowing too much grammatical noise.

This is an experiment only.
Do NOT use this file as the final production implementation yet.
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

DATA_PATH = Path("data/final/government_data_tokenized.jsonl")
OUTPUT_PATH = Path("temp_keyphrase_ner_e5_results.txt")

MODEL_NAME = "intfloat/multilingual-e5-base"

RANDOM_SEED = 42
SAMPLE_PER_LANGUAGE = 20

YAKE_TOP = 10
YAKE_DEDUP_LIMIT = 0.9

E5_TOP_K = 5


# ============================================================
# LANGUAGE CONFIG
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
# BASIC FILTER CONFIG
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
# UTILITY FUNCTIONS
# ============================================================

def normalize_phrase(phrase: str) -> str:
    """
    Normalize whitespace and remove punctuation from phrase boundaries.
    """
    phrase = phrase.strip()

    phrase = phrase.strip(
        ".,!?;:'\"()[]{}<>।,॥:;!?\"'“”‘’-–—"
    )

    phrase = re.sub(r"\s+", " ", phrase)

    return phrase.strip()


def contains_sentence_boundary(phrase: str) -> bool:
    """
    Reject phrases containing obvious sentence boundaries.
    """
    return bool(re.search(r"[.!?।॥]", phrase))


def word_count(phrase: str) -> int:
    return len(phrase.split())


def has_temporal_noise(phrase: str, language: str) -> bool:
    words = phrase.lower().split()

    if language == "en":
        return any(word in EN_TEMPORAL for word in words)

    if language == "hi":
        return any(word in HI_TEMPORAL for word in words)

    if language == "mr":
        return any(word in MR_TEMPORAL for word in words)

    return False


def bad_start(phrase: str, language: str) -> bool:
    words = phrase.lower().split()

    if not words:
        return True

    if language == "en":
        return words[0] in EN_BAD_STARTS

    return False


def bad_ending(phrase: str, language: str) -> bool:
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


def is_basic_quality_phrase(phrase: str, language: str) -> bool:
    """
    Basic deterministic quality filter.

    Important:
    This filter intentionally does NOT remove entity-like phrases.
    NER-aware protection is handled separately.
    """

    phrase = normalize_phrase(phrase)

    if not phrase:
        return False

    # Key phrase must contain at least two words.
    if word_count(phrase) < 2:
        return False

    # Avoid sentence fragments containing punctuation boundaries.
    if contains_sentence_boundary(phrase):
        return False

    # Temporal noise.
    if has_temporal_noise(phrase, language):
        return False

    # English modal/auxiliary patterns.
    if bad_start(phrase, language):
        return False

    # Grammatical endings.
    if bad_ending(phrase, language):
        return False

    return True


# ============================================================
# YAKE
# ============================================================

def get_yake_candidates(text: str, language: str):
    """
    Generate n=2 and n=3 YAKE candidates.
    """

    all_candidates = []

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
            phrase = normalize_phrase(phrase)

            if not phrase:
                continue

            all_candidates.append(
                {
                    "phrase": phrase,
                    "yake_score": float(score),
                    "ngram": ngram_size,
                }
            )

    # Remove exact duplicate phrases.
    unique = {}

    for item in all_candidates:

        key = item["phrase"].casefold()

        if key not in unique:
            unique[key] = item
        else:
            # Keep the better YAKE score.
            if item["yake_score"] < unique[key]["yake_score"]:
                unique[key] = item

    return list(unique.values())


# ============================================================
# REDUNDANCY FILTER
# ============================================================

def remove_redundant_shorter_phrases(candidates):
    """
    If a longer phrase contains a shorter candidate phrase,
    keep the longer phrase.

    Example:
        "Auxiliary Power Units"
        "Power Units"

    Keep the longer phrase.

    This is intentionally conservative.
    """

    phrases = [item["phrase"] for item in candidates]

    sorted_phrases = sorted(
        phrases,
        key=lambda x: len(x.split()),
        reverse=True,
    )

    kept = []

    for phrase in sorted_phrases:

        phrase_lower = phrase.casefold()

        redundant = False

        for longer in kept:

            longer_lower = longer.casefold()

            if phrase_lower == longer_lower:
                redundant = True
                break

            if (
                len(phrase.split()) < len(longer.split())
                and phrase_lower in longer_lower
            ):
                redundant = True
                break

        if not redundant:
            kept.append(phrase)

    kept_set = set(x.casefold() for x in kept)

    return [
        item
        for item in candidates
        if item["phrase"].casefold() in kept_set
    ]


# ============================================================
# NER-AWARE PROTECTION
# ============================================================

def get_ner_entity_texts(text: str, language: str):
    """
    Run the existing project NER implementation and collect
    entity texts.

    Entity labels currently produced by ner.py:
        PERSON
        ORGANIZATION
        LOCATION
    """

    try:
        result = extract_entities(
            text=text,
            language=language,
        )

    except Exception as exc:
        print(
            f"[WARNING] NER failed for language={language}: {exc}"
        )
        return set()

    entity_texts = set()

    for entity in result.get("entities", []):

        entity_text = normalize_phrase(
            entity.get("text", "")
        )

        if entity_text:
            entity_texts.add(
                entity_text.casefold()
            )

    return entity_texts


def overlaps_with_entity(
    phrase: str,
    entity_texts: set[str],
) -> bool:
    """
    Check whether a candidate phrase contains or overlaps
    with a recognized NER entity.

    This is deliberately conservative.

    Example:
        NER: "Narendra Modi"
        Phrase: "Prime Minister Narendra Modi"

    -> protected

    We do NOT automatically say that every entity phrase is
    a good key phrase. Protection only means:
        "don't throw it away during quality filtering."
    """

    phrase_lower = phrase.casefold()

    phrase_tokens = phrase_lower.split()

    if not phrase_tokens:
        return False

    for entity in entity_texts:

        entity_tokens = entity.split()

        if not entity_tokens:
            continue

        # Exact match.
        if phrase_lower == entity:
            return True

        # Candidate contains full entity.
        if entity in phrase_lower:
            return True

        # Token overlap.
        overlap = set(entity_tokens) & set(phrase_tokens)

        if len(entity_tokens) >= 2:
            if len(overlap) >= 2:
                return True

    return False


# ============================================================
# TWO PIPELINES
# ============================================================

def pipeline_a_basic_filter(
    text: str,
    language: str,
):
    """
    Pipeline A:
        YAKE -> Basic Filter
    """

    candidates = get_yake_candidates(
        text=text,
        language=language,
    )

    filtered = []

    for item in candidates:

        if is_basic_quality_phrase(
            item["phrase"],
            language,
        ):
            filtered.append(item)

    filtered = remove_redundant_shorter_phrases(
        filtered
    )

    return filtered


def pipeline_b_ner_aware(
    text: str,
    language: str,
):
    """
    Pipeline B:
        YAKE -> Basic Filter -> NER-aware protection

    Important:
    NER protection is used to prevent valid entity-containing
    phrases from being removed.

    It is NOT used as a quality score.
    """

    candidates = get_yake_candidates(
        text=text,
        language=language,
    )

    entity_texts = get_ner_entity_texts(
        text=text,
        language=language,
    )

    filtered = []

    for item in candidates:

        phrase = item["phrase"]

        basic_ok = is_basic_quality_phrase(
            phrase,
            language,
        )

        entity_overlap = overlaps_with_entity(
            phrase,
            entity_texts,
        )

        # Normal candidates need to pass the quality filter.
        #
        # Entity-containing candidates are protected from
        # over-aggressive quality removal.
        if basic_ok or entity_overlap:

            item = dict(item)

            item["ner_protected"] = bool(
                entity_overlap and not basic_ok
            )

            filtered.append(item)

    filtered = remove_redundant_shorter_phrases(
        filtered
    )

    return filtered, entity_texts


# ============================================================
# E5 RERANKING
# ============================================================

def load_e5_model():
    print("\nLoading Multilingual-E5 model...")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device: {device}")

    model = SentenceTransformer(
        MODEL_NAME,
        device=device,
    )

    return model


def e5_rerank(
    model,
    text: str,
    candidates,
    top_k=E5_TOP_K,
):
    """
    Rank candidate phrases against the document text using
    multilingual-e5-base.
    """

    if not candidates:
        return []

    query_text = f"query: {text}"

    candidate_texts = [
        f"passage: {item['phrase']}"
        for item in candidates
    ]

    query_embedding = model.encode(
        query_text,
        normalize_embeddings=True,
        convert_to_tensor=True,
    )

    candidate_embeddings = model.encode(
        candidate_texts,
        normalize_embeddings=True,
        convert_to_tensor=True,
    )

    scores = torch.matmul(
        candidate_embeddings,
        query_embedding,
    )

    ranked_indices = torch.argsort(
        scores,
        descending=True,
    )

    results = []

    for index in ranked_indices[:top_k]:

        index = int(index)

        item = dict(candidates[index])

        item["e5_score"] = float(
            scores[index].item()
        )

        results.append(item)

    return results


# ============================================================
# DATASET
# ============================================================

def load_dataset():

    records = []

    with DATA_PATH.open(
        "r",
        encoding="utf-8",
    ) as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            records.append(
                json.loads(line)
            )

    return records


def sample_records(records):

    by_language = {
        "en": [],
        "hi": [],
        "mr": [],
    }

    for record in records:

        language = record.get(
            "Detected_Language",
            record.get("Language"),
        )

        if language in by_language:
            by_language[language].append(record)

    rng = random.Random(RANDOM_SEED)

    sampled = []

    for language in ("en", "hi", "mr"):

        language_records = by_language[language]

        selected = rng.sample(
            language_records,
            SAMPLE_PER_LANGUAGE,
        )

        sampled.extend(selected)

    return sampled


# ============================================================
# OUTPUT HELPERS
# ============================================================

def format_phrase(item):
    protected = ""

    if item.get("ner_protected"):
        protected = " [NER-PROTECTED]"

    return (
        f"{item['phrase']}"
        f" | YAKE={item['yake_score']:.4f}"
        f" | E5={item.get('e5_score', 0.0):.4f}"
        f"{protected}"
    )


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 80)
    print("KEY PHRASE NER + E5 EXPERIMENT")
    print("=" * 80)

    records = load_dataset()

    print(f"Total dataset records: {len(records)}")

    sampled = sample_records(records)

    print(
        f"Sampled records: {len(sampled)} "
        f"(20 EN + 20 HI + 20 MR)"
    )

    model = load_e5_model()

    output_lines = []

    output_lines.append(
        "KEY PHRASE NER-AWARE + E5 EXPERIMENT"
    )
    output_lines.append("=" * 80)
    output_lines.append(
        "Pipeline A: YAKE -> Basic Filter -> E5"
    )
    output_lines.append(
        "Pipeline B: YAKE -> Basic Filter -> NER Protection -> E5"
    )
    output_lines.append("")

    stats = {
        "en": {
            "records": 0,
            "a_candidates": 0,
            "b_candidates": 0,
            "ner_protected": 0,
        },
        "hi": {
            "records": 0,
            "a_candidates": 0,
            "b_candidates": 0,
            "ner_protected": 0,
        },
        "mr": {
            "records": 0,
            "a_candidates": 0,
            "b_candidates": 0,
            "ner_protected": 0,
        },
    }

    for record_number, record in enumerate(
        sampled,
        start=1,
    ):

        text = record.get("Text", "").strip()

        language = record.get(
            "Detected_Language",
            record.get("Language"),
        )

        record_id = record.get(
            "ID",
            f"record_{record_number}",
        )

        if not text:
            continue

        if language not in {"en", "hi", "mr"}:
            continue

        stats[language]["records"] += 1

        print(
            f"\n[{record_number}/{len(sampled)}] "
            f"{language.upper()} | {record_id}"
        )

        # ----------------------------------------------------
        # Pipeline A
        # ----------------------------------------------------

        candidates_a = pipeline_a_basic_filter(
            text=text,
            language=language,
        )

        ranked_a = e5_rerank(
            model=model,
            text=text,
            candidates=candidates_a,
        )

        # ----------------------------------------------------
        # Pipeline B
        # ----------------------------------------------------

        candidates_b, entity_texts = pipeline_b_ner_aware(
            text=text,
            language=language,
        )

        ranked_b = e5_rerank(
            model=model,
            text=text,
            candidates=candidates_b,
        )

        protected_count = sum(
            1
            for item in candidates_b
            if item.get("ner_protected")
        )

        stats[language]["a_candidates"] += len(
            candidates_a
        )

        stats[language]["b_candidates"] += len(
            candidates_b
        )

        stats[language]["ner_protected"] += (
            protected_count
        )

        # ----------------------------------------------------
        # Console output
        # ----------------------------------------------------

        print(
            f"Pipeline A candidates: {len(candidates_a)}"
        )

        print(
            f"Pipeline B candidates: {len(candidates_b)}"
        )

        print(
            f"NER entities detected: {len(entity_texts)}"
        )

        print(
            f"NER-protected phrases: {protected_count}"
        )

        print("\n--- PIPELINE A: BASIC FILTER + E5 ---")

        for rank, item in enumerate(
            ranked_a,
            start=1,
        ):
            print(
                f"{rank}. {format_phrase(item)}"
            )

        print(
            "\n--- PIPELINE B: NER-AWARE + E5 ---"
        )

        for rank, item in enumerate(
            ranked_b,
            start=1,
        ):
            print(
                f"{rank}. {format_phrase(item)}"
            )

        # ----------------------------------------------------
        # Save detailed output
        # ----------------------------------------------------

        output_lines.append("")
        output_lines.append(
            "=" * 80
        )
        output_lines.append(
            f"RECORD {record_number} | "
            f"{language.upper()} | {record_id}"
        )
        output_lines.append(
            f"TEXT: {text}"
        )

        output_lines.append("")
        output_lines.append(
            "--- NER ENTITIES ---"
        )

        if entity_texts:
            for entity in sorted(entity_texts):
                output_lines.append(
                    f"- {entity}"
                )
        else:
            output_lines.append(
                "- None"
            )

        output_lines.append("")
        output_lines.append(
            "--- PIPELINE A: BASIC FILTER + E5 ---"
        )

        for rank, item in enumerate(
            ranked_a,
            start=1,
        ):
            output_lines.append(
                f"{rank}. {format_phrase(item)}"
            )

        output_lines.append("")
        output_lines.append(
            "--- PIPELINE B: NER-AWARE + E5 ---"
        )

        for rank, item in enumerate(
            ranked_b,
            start=1,
        ):
            output_lines.append(
                f"{rank}. {format_phrase(item)}"
            )

    # ========================================================
    # SUMMARY
    # ========================================================

    output_lines.append("")
    output_lines.append("")
    output_lines.append(
        "=" * 80
    )
    output_lines.append(
        "EXPERIMENT SUMMARY"
    )
    output_lines.append(
        "=" * 80
    )

    total_a = 0
    total_b = 0
    total_protected = 0

    for language in ("en", "hi", "mr"):

        data = stats[language]

        total_a += data["a_candidates"]
        total_b += data["b_candidates"]
        total_protected += data["ner_protected"]

        output_lines.append(
            f"{language.upper()} : "
            f"{data['records']} records | "
            f"A={data['a_candidates']} candidates | "
            f"B={data['b_candidates']} candidates | "
            f"NER-protected={data['ner_protected']}"
        )

    output_lines.append("")
    output_lines.append(
        f"TOTAL Pipeline A candidates : {total_a}"
    )
    output_lines.append(
        f"TOTAL Pipeline B candidates : {total_b}"
    )
    output_lines.append(
        f"TOTAL NER-protected phrases : {total_protected}"
    )

    output_lines.append("")
    output_lines.append(
        "Interpretation:"
    )
    output_lines.append(
        "- NER protection should preserve valid entity-containing phrases."
    )
    output_lines.append(
        "- NER protection must NOT be treated as proof that a phrase is semantically useful."
    )
    output_lines.append(
        "- E5 is used for semantic reranking, not grammaticality detection."
    )
    output_lines.append(
        "- This experiment is for strategy selection only."
    )

    OUTPUT_PATH.write_text(
        "\n".join(output_lines),
        encoding="utf-8",
    )

    print("\n" + "=" * 80)
    print("EXPERIMENT COMPLETE")
    print("=" * 80)

    print(
        f"Results saved to: {OUTPUT_PATH}"
    )

    for language in ("en", "hi", "mr"):

        data = stats[language]

        print(
            f"{language.upper()} : "
            f"{data['records']} records | "
            f"A={data['a_candidates']} | "
            f"B={data['b_candidates']} | "
            f"NER-protected={data['ner_protected']}"
        )

    print(
        f"TOTAL A candidates : {total_a}"
    )

    print(
        f"TOTAL B candidates : {total_b}"
    )

    print(
        f"TOTAL NER protected : {total_protected}"
    )


if __name__ == "__main__":
    main()