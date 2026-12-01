"""
Temporary experiment:
YAKE -> Basic Filtering -> Language-aware Quality Scoring -> E5 Ranking
-> Redundancy Removal

Purpose:
Evaluate whether language-aware phrase-quality scoring improves
Key Phrase Extraction quality before creating the final implementation.
"""

from pathlib import Path
import json
import re
import random
from collections import Counter

import numpy as np
from yake import KeywordExtractor
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

DATA_FILE = Path("data/final/government_data_tokenized.jsonl")
OUTPUT_FILE = Path("temp_keyphrase_quality_results.txt")

MODEL_NAME = "intfloat/multilingual-e5-base"

SAMPLE_PER_LANGUAGE = 20
RANDOM_SEED = 42

YAKE_TOP = 10
YAKE_DEDUP = 0.9

E5_TOP_K = 5

# Quality score weights
LENGTH_BONUS = 0.10
CONTENT_RATIO_BONUS = 0.20
VERB_FRAGMENT_PENALTY = 0.35
BAD_START_PENALTY = 0.25
BAD_END_PENALTY = 0.30
TEMPORAL_PENALTY = 0.25
PUNCTUATION_PENALTY = 0.20


# ============================================================
# LANGUAGE STOPWORDS
# ============================================================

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


# ============================================================
# QUALITY RULES
# ============================================================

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
    "shall",
    "may",
    "might",
}

EN_BAD_ENDS = {
    "will",
    "would",
    "can",
    "could",
    "should",
    "must",
    "has",
    "have",
    "had",
    "shall",
    "may",
    "might",
    "said",
    "says",
}

EN_FRAGMENT_WORDS = {
    "visit",
    "provide",
    "procure",
    "highlighted",
    "distribute",
    "combine",
    "purchase",
    "said",
    "says",
}

HI_BAD_STARTS = {
    "उन्होंने",
    "इन्होंने",
    "आगे",
    "इसके",
    "इससे",
    "जिनमें",
    "जिसमें",
    "वाले",
    "वाली",
    "वाला",
}

HI_BAD_ENDS = {
    "कहा",
    "कहा है",
    "किया",
    "किया है",
    "करते हुए",
    "करते",
    "रहा है",
    "रही है",
    "रहे हैं",
    "दिया",
    "दिया है",
    "दी",
    "दीं",
    "बनाते",
    "बनाने",
    "बदल",
}

HI_FRAGMENT_WORDS = {
    "कहा",
    "किया",
    "करते",
    "बदल",
    "रहा",
    "रही",
    "रहे",
    "दिया",
    "दी",
    "दीं",
    "बनाते",
    "बनाने",
}

MR_BAD_STARTS = {
    "त्यांनी",
    "यांनी",
    "यांना",
    "यांच्या",
    "राज्यपालांनी",
    "राज्यपालांच्या",
}

MR_BAD_ENDS = {
    "आहे",
    "आहेत",
    "होते",
    "केले",
    "केली",
    "केला",
    "सांगितले",
    "करण्यात",
    "यांनी",
    "यांना",
    "म्हणाले",
    "आले",
}

MR_FRAGMENT_WORDS = {
    "आहे",
    "आहेत",
    "होते",
    "केले",
    "केली",
    "केला",
    "सांगितले",
    "करण्यात",
    "म्हणाले",
    "आले",
    "उभारली",
}


TEMPORAL_WORDS = {
    "en": {
        "today",
        "yesterday",
        "tomorrow",
    },

    "hi": {
        "आज",
        "कल",
        "कल",
        "आजकल",
    },

    "mr": {
        "आज",
        "काल",
        "उद्या",
    },
}


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_phrase(text: str) -> str:
    """Normalize whitespace and surrounding punctuation."""

    text = text.strip()

    text = text.strip(
        ".,!?;:'\"()[]{}<>।,॥:;!?\"'“”‘’"
    )

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def phrase_words(phrase: str):
    return phrase.split()


# ============================================================
# BASIC FILTER
# ============================================================

def basic_filter(phrase: str, language: str) -> bool:
    """
    Basic deterministic filtering.

    This stage removes obvious fragments but intentionally does NOT
    use NER and does NOT use E5.
    """

    phrase = normalize_phrase(phrase)

    if not phrase:
        return False

    words = phrase_words(phrase)

    # Key phrase must contain at least 2 words.
    if len(words) < 2:
        return False

    # Prevent very long sentence-like candidates.
    if len(words) > 6:
        return False

    # Sentence boundary contamination.
    if any(mark in phrase for mark in [".", "।", "॥"]):
        return False

    # Language-specific temporal filtering.
    lower_phrase = phrase.lower()

    if language == "en":
        if any(
            word in lower_phrase.split()
            for word in TEMPORAL_WORDS["en"]
        ):
            return False

    elif language == "hi":
        if any(
            word in words
            for word in TEMPORAL_WORDS["hi"]
        ):
            return False

    elif language == "mr":
        if any(
            word in words
            for word in TEMPORAL_WORDS["mr"]
        ):
            return False

    return True


# ============================================================
# LANGUAGE-AWARE QUALITY SCORING
# ============================================================

def quality_score(phrase: str, language: str):
    """
    Return:
        score
        reasons

    Higher score = better key-phrase candidate.
    """

    phrase = normalize_phrase(phrase)
    words = phrase_words(phrase)

    if not words:
        return 0.0, ["empty"]

    score = 1.0
    reasons = []

    lower_words = [w.lower() for w in words]

    # --------------------------------------------------------
    # Length
    # --------------------------------------------------------

    if 2 <= len(words) <= 3:
        score += LENGTH_BONUS
        reasons.append("good_length")

    elif len(words) == 4:
        score += LENGTH_BONUS * 0.5
        reasons.append("acceptable_length")

    elif len(words) >= 5:
        score -= 0.10
        reasons.append("long_phrase")

    # --------------------------------------------------------
    # Content-word ratio
    # --------------------------------------------------------

    stopwords = STOPWORDS[language]

    content_words = [
        w for w in words
        if w.lower() not in stopwords
    ]

    content_ratio = len(content_words) / len(words)

    if content_ratio >= 0.75:
        score += CONTENT_RATIO_BONUS
        reasons.append("high_content_ratio")

    elif content_ratio >= 0.50:
        score += CONTENT_RATIO_BONUS * 0.5
        reasons.append("medium_content_ratio")

    else:
        score -= 0.15
        reasons.append("low_content_ratio")

    # --------------------------------------------------------
    # Language-specific rules
    # --------------------------------------------------------

    if language == "en":

        if lower_words[0] in EN_BAD_STARTS:
            score -= BAD_START_PENALTY
            reasons.append("bad_start")

        if lower_words[-1] in EN_BAD_ENDS:
            score -= BAD_END_PENALTY
            reasons.append("bad_end")

        if any(
            word in EN_FRAGMENT_WORDS
            for word in lower_words
        ):
            score -= VERB_FRAGMENT_PENALTY
            reasons.append("verb_fragment")

    elif language == "hi":

        if words[0] in HI_BAD_STARTS:
            score -= BAD_START_PENALTY
            reasons.append("bad_start")

        if words[-1] in HI_BAD_ENDS:
            score -= BAD_END_PENALTY
            reasons.append("bad_end")

        if any(
            word in HI_FRAGMENT_WORDS
            for word in words
        ):
            score -= VERB_FRAGMENT_PENALTY
            reasons.append("verb_fragment")

    elif language == "mr":

        if words[0] in MR_BAD_STARTS:
            score -= BAD_START_PENALTY
            reasons.append("bad_start")

        if words[-1] in MR_BAD_ENDS:
            score -= BAD_END_PENALTY
            reasons.append("bad_end")

        if any(
            word in MR_FRAGMENT_WORDS
            for word in words
        ):
            score -= VERB_FRAGMENT_PENALTY
            reasons.append("verb_fragment")

    # --------------------------------------------------------
    # Temporal contamination
    # --------------------------------------------------------

    temporal_words = TEMPORAL_WORDS[language]

    if any(
        word.lower() in temporal_words
        for word in lower_words
    ):
        score -= TEMPORAL_PENALTY
        reasons.append("temporal")

    # --------------------------------------------------------
    # Punctuation
    # --------------------------------------------------------

    if re.search(r"[!?;:,]", phrase):
        score -= PUNCTUATION_PENALTY
        reasons.append("punctuation")

    return max(score, 0.0), reasons


# ============================================================
# YAKE
# ============================================================

def generate_yake_candidates(text: str, language: str):
    """
    Generate candidates using YAKE n=2 and n=3.
    """

    candidates = []

    for ngram in (2, 3):

        extractor = KeywordExtractor(
            lan=language,
            n=ngram,
            dedup_lim=YAKE_DEDUP,
            top=YAKE_TOP,
        )

        results = extractor.extract_keywords(text)

        for phrase, yake_score in results:

            phrase = normalize_phrase(phrase)

            if not basic_filter(phrase, language):
                continue

            candidates.append({
                "phrase": phrase,
                "yake_score": float(yake_score),
                "ngram": ngram,
            })

    # Remove duplicate phrases.
    unique = {}

    for item in candidates:

        phrase = item["phrase"]

        if phrase not in unique:
            unique[phrase] = item

        else:
            # Keep the better YAKE score.
            if item["yake_score"] < unique[phrase]["yake_score"]:
                unique[phrase] = item

    return list(unique.values())


# ============================================================
# E5 MODEL
# ============================================================

print("=" * 70)
print("Loading Multilingual-E5 model...")
print("=" * 70)

model = SentenceTransformer(MODEL_NAME)


def e5_rank(text: str, candidates):
    """
    Semantic ranking using Multilingual-E5.
    """

    if not candidates:
        return []

    query_embedding = model.encode(
        [f"query: {text}"],
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]

    candidate_texts = [
        f"passage: {item['phrase']}"
        for item in candidates
    ]

    candidate_embeddings = model.encode(
        candidate_texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    scores = np.dot(
        candidate_embeddings,
        query_embedding
    )

    results = []

    for item, semantic_score in zip(
        candidates,
        scores
    ):

        q_score, reasons = quality_score(
            item["phrase"],
            current_language,
        )

        # Quality score is used as a ranking adjustment.
        #
        # E5 remains the main semantic signal.
        final_score = (
            float(semantic_score)
            + 0.15 * q_score
        )

        results.append({
            **item,
            "e5_score": float(semantic_score),
            "quality_score": float(q_score),
            "final_score": float(final_score),
            "quality_reasons": reasons,
        })

    results.sort(
        key=lambda x: x["final_score"],
        reverse=True,
    )

    return results


# ============================================================
# REDUNDANCY REMOVAL
# ============================================================

def remove_redundancy(results, top_k=E5_TOP_K):
    """
    Remove obvious shorter phrases when they are contained
    inside a stronger longer phrase.

    Example:
        Prime Minister Narendra Modi
        Narendra Modi

    Keep the stronger complete phrase first.
    """

    selected = []

    for item in results:

        phrase = item["phrase"].lower()

        redundant = False

        for existing in selected:

            existing_phrase = existing["phrase"].lower()

            if (
                phrase != existing_phrase
                and phrase in existing_phrase
            ):
                redundant = True
                break

        if not redundant:
            selected.append(item)

        if len(selected) >= top_k:
            break

    return selected


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    records = []

    with DATA_FILE.open(
        "r",
        encoding="utf-8",
    ) as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            records.append(json.loads(line))

    return records


# ============================================================
# SAMPLE
# ============================================================

def create_sample(records):

    grouped = {
        "en": [],
        "hi": [],
        "mr": [],
    }

    for record in records:

        language = record.get(
            "Detected_Language",
            record.get("Language"),
        )

        if language in grouped:
            grouped[language].append(record)

    random.seed(RANDOM_SEED)

    sample = []

    for language in ("en", "hi", "mr"):

        selected = random.sample(
            grouped[language],
            SAMPLE_PER_LANGUAGE,
        )

        sample.extend(
            (language, record)
            for record in selected
        )

    return sample


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    global current_language

    records = load_data()

    print()
    print("Loaded records:", len(records))

    sample = create_sample(records)

    print(
        f"Sample: {len(sample)} records "
        f"({SAMPLE_PER_LANGUAGE} per language)"
    )

    output_lines = []

    output_lines.append(
        "KEY PHRASE QUALITY SCORING EXPERIMENT"
    )
    output_lines.append(
        "=" * 70
    )

    stats = Counter()

    for index, (language, record) in enumerate(
        sample,
        start=1,
    ):

        current_language = language

        record_id = record.get(
            "ID",
            record.get("id", "UNKNOWN"),
        )

        text = record.get("Text", "").strip()

        if not text:
            continue

        candidates = generate_yake_candidates(
            text,
            language,
        )

        stats[f"{language}_before"] += len(candidates)

        ranked = e5_rank(
            text,
            candidates,
        )

        final_results = remove_redundancy(
            ranked,
            top_k=E5_TOP_K,
        )

        stats[f"{language}_after"] += len(
            final_results
        )

        output_lines.append("")
        output_lines.append(
            "=" * 70
        )
        output_lines.append(
            f"{index}. {record_id} [{language}]"
        )
        output_lines.append(
            f"TEXT: {text[:300]}"
        )
        output_lines.append(
            "-" * 70
        )

        for rank, item in enumerate(
            final_results,
            start=1,
        ):

            output_lines.append(
                f"{rank}. {item['phrase']}"
            )

            output_lines.append(
                f"   YAKE       : "
                f"{item['yake_score']:.4f}"
            )

            output_lines.append(
                f"   E5         : "
                f"{item['e5_score']:.4f}"
            )

            output_lines.append(
                f"   QUALITY    : "
                f"{item['quality_score']:.4f}"
            )

            output_lines.append(
                f"   FINAL      : "
                f"{item['final_score']:.4f}"
            )

            output_lines.append(
                f"   REASONS    : "
                f"{', '.join(item['quality_reasons'])}"
            )

    # ========================================================
    # SUMMARY
    # ========================================================

    output_lines.append("")
    output_lines.append("")
    output_lines.append(
        "=" * 70
    )
    output_lines.append(
        "EXPERIMENT SUMMARY"
    )
    output_lines.append(
        "=" * 70
    )

    total_before = 0
    total_after = 0

    for language in ("en", "hi", "mr"):

        before = stats[f"{language}_before"]
        after = stats[f"{language}_after"]

        total_before += before
        total_after += after

        removed = before - after

        output_lines.append(
            f"{language.upper()} : "
            f"{before} candidates before ranking | "
            f"{after} final | "
            f"{removed} not selected"
        )

    output_lines.append("")
    output_lines.append(
        f"TOTAL candidates : {total_before}"
    )
    output_lines.append(
        f"TOTAL final      : {total_after}"
    )

    OUTPUT_FILE.write_text(
        "\n".join(output_lines),
        encoding="utf-8",
    )

    print()
    print("=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)

    for language in ("en", "hi", "mr"):

        before = stats[f"{language}_before"]
        after = stats[f"{language}_after"]

        print(
            f"{language.upper()} : "
            f"{before} candidates → "
            f"{after} final"
        )

    print()
    print(
        "Output saved to:",
        OUTPUT_FILE,
    )


if __name__ == "__main__":
    main()