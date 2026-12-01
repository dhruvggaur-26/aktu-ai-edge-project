"""
Temporary Key Phrase Extraction Experiment

Pipeline:
YAKE n=2+n=3
    -> Basic filtering
    -> Structural phrase filtering
    -> E5 semantic ranking
    -> Phrase-family deduplication

Purpose:
Reduce grammatical/incomplete phrases and redundant phrase variants
before freezing the final Key Phrase Extraction implementation.
"""

from pathlib import Path
import json
import random
import re
from collections import Counter

import numpy as np
from yake import KeywordExtractor
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIG
# ============================================================

DATA_FILE = Path(
    "data/final/government_data_tokenized.jsonl"
)

OUTPUT_FILE = Path(
    "temp_keyphrase_structural_results.txt"
)

MODEL_NAME = "intfloat/multilingual-e5-base"

SAMPLE_PER_LANGUAGE = 20
RANDOM_SEED = 42

YAKE_TOP = 10
YAKE_DEDUP = 0.9

TOP_K = 5


# ============================================================
# STOPWORDS
# ============================================================

STOPWORDS = {
    "en": {
        "the", "a", "an", "to", "and", "for", "of",
        "in", "on", "is", "are", "was", "were", "with",
        "by", "from", "this", "that", "as"
    },

    "hi": {
        "और", "के", "की", "का", "को", "से", "में",
        "पर", "ने", "लिए", "यह", "एक", "जो", "या",
        "है", "हैं", "था", "थे", "कर", "करने", "तथा",
        "भी"
    },

    "mr": {
        "आणि", "च्या", "चे", "ची", "ने", "ला", "ली",
        "ले", "साठी", "मध्ये", "वर", "हा", "ही", "हे",
        "एक", "असे", "यांनी", "यांना", "यांच्या", "तसेच"
    },
}


# ============================================================
# LANGUAGE-SPECIFIC STRUCTURAL RULES
# ============================================================

EN_BAD_STARTS = {
    "will",
    "would",
    "can",
    "could",
    "should",
    "must",
    "may",
    "might",
    "shall",
    "has",
    "have",
    "had",
}

EN_BAD_ENDS = {
    "will",
    "would",
    "can",
    "could",
    "should",
    "must",
    "may",
    "might",
    "shall",
    "has",
    "have",
    "had",
    "said",
    "says",
    "provide",
    "offers",
    "offered",
    "highlighted",
    "distribute",
    "combine",
    "visit",
    "purchase",
}

EN_VERB_FRAGMENTS = {
    "visit",
    "visited",
    "provide",
    "provides",
    "procure",
    "procures",
    "purchase",
    "purchases",
    "highlight",
    "highlights",
    "highlighted",
    "distribute",
    "distributes",
    "distributed",
    "combine",
    "combines",
    "combined",
    "said",
    "says",
    "offers",
    "offered",
    "provide",
    "providing",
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
    "करते",
    "करने",
}

HI_BAD_ENDS = {
    "कहा",
    "कहा है",
    "किया",
    "किया है",
    "करते हुए",
    "करते",
    "रहा",
    "रहा है",
    "रही",
    "रही है",
    "रहे",
    "रहे हैं",
    "दिया",
    "दिया है",
    "दी",
    "दीं",
    "बनाते",
    "बनाते हैं",
    "बनाने",
    "बदल",
    "मिलेगा",
    "मिलेगी",
}

HI_VERB_FRAGMENTS = {
    "कहा",
    "किया",
    "करते",
    "रहा",
    "रही",
    "रहे",
    "दिया",
    "दी",
    "दीं",
    "बनाते",
    "बनाने",
    "बदल",
    "मिलेगा",
    "मिलेगी",
    "हुआ",
    "हुई",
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
    "होता",
    "होती",
    "केले",
    "केली",
    "केला",
    "सांगितले",
    "करण्यात",
    "यांनी",
    "यांना",
    "म्हणाले",
    "आले",
    "उभारली",
    "कराव्यात",
    "घेण्याची",
}

MR_VERB_FRAGMENTS = {
    "आहे",
    "आहेत",
    "होते",
    "होता",
    "होती",
    "केले",
    "केली",
    "केला",
    "सांगितले",
    "करण्यात",
    "म्हणाले",
    "आले",
    "उभारली",
    "कराव्यात",
    "घेण्याची",
}


TEMPORAL = {
    "en": {
        "today",
        "yesterday",
        "tomorrow",
    },

    "hi": {
        "आज",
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
# NORMALIZATION
# ============================================================

def normalize_phrase(phrase: str) -> str:
    phrase = phrase.strip()

    phrase = phrase.strip(
        ".,!?;:'\"()[]{}<>।,॥:;!?\"'“”‘’"
    )

    phrase = re.sub(r"\s+", " ", phrase)

    return phrase.strip()


def words(phrase: str):
    return phrase.split()


# ============================================================
# BASIC FILTER
# ============================================================

def basic_filter(
    phrase: str,
    language: str,
) -> bool:

    phrase = normalize_phrase(phrase)

    if not phrase:
        return False

    token_list = words(phrase)

    # Key phrase must contain at least 2 words.
    if len(token_list) < 2:
        return False

    # Avoid sentence-like candidates.
    if len(token_list) > 6:
        return False

    # Sentence punctuation inside candidate.
    if any(
        mark in phrase
        for mark in [".", "।", "॥"]
    ):
        return False

    # Temporal contamination.
    temporal_words = TEMPORAL[language]

    lower_tokens = [
        token.lower()
        for token in token_list
    ]

    if any(
        token in temporal_words
        for token in lower_tokens
    ):
        return False

    return True


# ============================================================
# STRUCTURAL FILTER
# ============================================================

def structural_filter(
    phrase: str,
    language: str,
):
    """
    Returns:
        (keep, reasons)

    This filter is intentionally conservative.

    It tries to reject:
    - sentence fragments
    - obvious verb phrases
    - auxiliary constructions
    - incomplete grammatical chunks

    It does NOT use NER.
    """

    phrase = normalize_phrase(phrase)

    token_list = words(phrase)

    if len(token_list) < 2:
        return False, ["too_short"]

    lower_tokens = [
        token.lower()
        for token in token_list
    ]

    reasons = []

    # --------------------------------------------------------
    # English
    # --------------------------------------------------------

    if language == "en":

        first = lower_tokens[0]
        last = lower_tokens[-1]

        if first in EN_BAD_STARTS:
            return False, ["bad_start"]

        if last in EN_BAD_ENDS:
            return False, ["bad_end"]

        if any(
            token in EN_VERB_FRAGMENTS
            for token in lower_tokens
        ):
            # Do not automatically reject every occurrence.
            # Only reject if the verb appears in a likely
            # sentence-fragment position.
            if (
                first in EN_VERB_FRAGMENTS
                or last in EN_VERB_FRAGMENTS
            ):
                return False, ["verb_fragment"]

        # Phrase ending with a modal/auxiliary.
        if last in {
            "can",
            "could",
            "will",
            "would",
            "should",
            "must",
            "may",
            "might",
        }:
            return False, ["auxiliary_end"]

    # --------------------------------------------------------
    # Hindi
    # --------------------------------------------------------

    elif language == "hi":

        first = token_list[0]
        last = token_list[-1]

        if first in HI_BAD_STARTS:
            return False, ["bad_start"]

        if last in HI_BAD_ENDS:
            return False, ["bad_end"]

        if (
            first in HI_VERB_FRAGMENTS
            or last in HI_VERB_FRAGMENTS
        ):
            return False, ["verb_fragment"]

        # Common sentence-style constructions.
        if (
            len(token_list) >= 2
            and token_list[-1] in {
                "रहा",
                "रही",
                "रहे",
                "कहा",
                "किया",
                "दिया",
                "दी",
                "दीं",
            }
        ):
            return False, ["sentence_fragment"]

    # --------------------------------------------------------
    # Marathi
    # --------------------------------------------------------

    elif language == "mr":

        first = token_list[0]
        last = token_list[-1]

        if first in MR_BAD_STARTS:
            return False, ["bad_start"]

        if last in MR_BAD_ENDS:
            return False, ["bad_end"]

        if (
            first in MR_VERB_FRAGMENTS
            or last in MR_VERB_FRAGMENTS
        ):
            return False, ["verb_fragment"]

    # --------------------------------------------------------
    # Generic punctuation checks
    # --------------------------------------------------------

    if re.search(
        r"[!?;]",
        phrase,
    ):
        return False, ["punctuation"]

    # Hyphenated editorial fragments.
    if "–" in phrase or "—" in phrase:
        # Keep normal compound words, but reject candidates
        # that clearly contain editorial title markers.
        if (
            "–" in phrase
            and (
                "राज्यपाल" in phrase
                or "मंत्री" in phrase
            )
        ):
            return False, ["editorial_fragment"]

    return True, ["accepted"]


# ============================================================
# YAKE CANDIDATES
# ============================================================

def generate_candidates(
    text: str,
    language: str,
):

    candidates = {}

    for ngram in (2, 3):

        extractor = KeywordExtractor(
            lan=language,
            n=ngram,
            dedup_lim=YAKE_DEDUP,
            top=YAKE_TOP,
        )

        results = extractor.extract_keywords(text)

        for phrase, score in results:

            phrase = normalize_phrase(phrase)

            if not basic_filter(
                phrase,
                language,
            ):
                continue

            keep, reasons = structural_filter(
                phrase,
                language,
            )

            if not keep:
                continue

            if phrase not in candidates:
                candidates[phrase] = {
                    "phrase": phrase,
                    "yake_score": float(score),
                    "ngram": ngram,
                    "filter_reasons": reasons,
                }

            else:

                if float(score) < candidates[
                    phrase
                ]["yake_score"]:

                    candidates[phrase][
                        "yake_score"
                    ] = float(score)

    return list(candidates.values())


# ============================================================
# E5
# ============================================================

print("=" * 70)
print("Loading Multilingual-E5 model...")
print("=" * 70)

model = SentenceTransformer(
    MODEL_NAME
)


def semantic_rank(
    text: str,
    candidates,
):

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
        query_embedding,
    )

    ranked = []

    for item, score in zip(
        candidates,
        scores,
    ):

        ranked.append({
            **item,
            "e5_score": float(score),
        })

    ranked.sort(
        key=lambda x: x["e5_score"],
        reverse=True,
    )

    return ranked


# ============================================================
# PHRASE FAMILY NORMALIZATION
# ============================================================

def normalize_family_phrase(
    phrase: str,
    language: str,
):
    """
    Used only for detecting obvious phrase families.

    Example:

        Prime Minister Narendra Modi
        Prime Minister Narendra
        Narendra Modi

    or

        जिष्णु देव वर्मा
        राज्यपाल जिष्णु देव वर्मा

    This does NOT change the actual output phrase.
    """

    text = normalize_phrase(
        phrase.lower()
    )

    # English honorific/title removal.
    if language == "en":

        removable_prefixes = [
            "prime minister ",
            "vice president ",
            "vice-president ",
            "minister ",
            "president ",
            "governor ",
            "shri ",
        ]

        changed = True

        while changed:

            changed = False

            for prefix in removable_prefixes:

                if text.startswith(prefix):

                    text = text[
                        len(prefix):
                    ].strip()

                    changed = True
                    break

    # Hindi title removal.
    elif language == "hi":

        removable_prefixes = [
            "प्रधानमंत्री ",
            "मंत्री ",
            "राष्ट्रपति ",
            "राज्यपाल ",
            "श्री ",
            "पीएम ",
        ]

        changed = True

        while changed:

            changed = False

            for prefix in removable_prefixes:

                if text.startswith(prefix):

                    text = text[
                        len(prefix):
                    ].strip()

                    changed = True
                    break

    # Marathi title removal.
    elif language == "mr":

        removable_prefixes = [
            "राज्यपाल ",
            "राष्ट्रपती ",
            "मंत्री ",
            "श्री ",
        ]

        changed = True

        while changed:

            changed = False

            for prefix in removable_prefixes:

                if text.startswith(prefix):

                    text = text[
                        len(prefix):
                    ].strip()

                    changed = True
                    break

    return text


# ============================================================
# PHRASE FAMILY DEDUPLICATION
# ============================================================

def phrase_family_dedup(
    ranked,
    language: str,
):

    selected = []

    families = []

    for item in ranked:

        phrase = item["phrase"]

        family = normalize_family_phrase(
            phrase,
            language,
        )

        phrase_tokens = set(
            words(
                phrase.lower()
            )
        )

        redundant = False

        for existing, existing_family in families:

            existing_tokens = set(
                words(
                    existing.lower()
                )
            )

            # Exact normalized family.
            if family == existing_family:
                redundant = True
                break

            # Strong token overlap for short phrases.
            if (
                len(phrase_tokens) >= 2
                and len(existing_tokens) >= 2
            ):

                intersection = (
                    phrase_tokens
                    & existing_tokens
                )

                union = (
                    phrase_tokens
                    | existing_tokens
                )

                jaccard = (
                    len(intersection)
                    / len(union)
                )

                if jaccard >= 0.80:
                    redundant = True
                    break

        if redundant:
            continue

        selected.append(item)
        families.append(
            (phrase, family)
        )

        if len(selected) >= TOP_K:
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

            if line:
                records.append(
                    json.loads(line)
                )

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
            grouped[language].append(
                record
            )

    random.seed(
        RANDOM_SEED
    )

    sample = []

    for language in (
        "en",
        "hi",
        "mr",
    ):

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
# MAIN
# ============================================================

def main():

    records = load_data()

    print()
    print(
        "Loaded records:",
        len(records),
    )

    sample = create_sample(
        records
    )

    print(
        f"Sample: {len(sample)} records "
        f"({SAMPLE_PER_LANGUAGE} per language)"
    )

    output = []

    output.append(
        "KEY PHRASE STRUCTURAL FILTER EXPERIMENT"
    )
    output.append(
        "=" * 70
    )

    stats = Counter()

    for index, (
        language,
        record,
    ) in enumerate(
        sample,
        start=1,
    ):

        record_id = record.get(
            "ID",
            record.get(
                "id",
                "UNKNOWN",
            ),
        )

        text = record.get(
            "Text",
            "",
        ).strip()

        if not text:
            continue

        candidates = generate_candidates(
            text,
            language,
        )

        stats[
            f"{language}_candidates"
        ] += len(candidates)

        ranked = semantic_rank(
            text,
            candidates,
        )

        final = phrase_family_dedup(
            ranked,
            language,
        )

        stats[
            f"{language}_final"
        ] += len(final)

        output.append("")
        output.append(
            "=" * 70
        )
        output.append(
            f"{index}. {record_id} [{language}]"
        )
        output.append(
            f"TEXT: {text[:300]}"
        )
        output.append(
            "-" * 70
        )

        for rank, item in enumerate(
            final,
            start=1,
        ):

            output.append(
                f"{rank}. {item['phrase']}"
            )

            output.append(
                f"   YAKE : "
                f"{item['yake_score']:.4f}"
            )

            output.append(
                f"   E5   : "
                f"{item['e5_score']:.4f}"
            )

            output.append(
                f"   NGRAM: "
                f"{item['ngram']}"
            )

            output.append(
                f"   FILTER: "
                f"{', '.join(item['filter_reasons'])}"
            )

    # ========================================================
    # SUMMARY
    # ========================================================

    output.append("")
    output.append("")
    output.append(
        "=" * 70
    )
    output.append(
        "EXPERIMENT SUMMARY"
    )
    output.append(
        "=" * 70
    )

    total_candidates = 0
    total_final = 0

    for language in (
        "en",
        "hi",
        "mr",
    ):

        candidates = stats[
            f"{language}_candidates"
        ]

        final = stats[
            f"{language}_final"
        ]

        total_candidates += candidates
        total_final += final

        output.append(
            f"{language.upper()} : "
            f"{candidates} candidates → "
            f"{final} final"
        )

    output.append("")
    output.append(
        f"TOTAL candidates : "
        f"{total_candidates}"
    )

    output.append(
        f"TOTAL final      : "
        f"{total_final}"
    )

    OUTPUT_FILE.write_text(
        "\n".join(output),
        encoding="utf-8",
    )

    print()
    print("=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)

    for language in (
        "en",
        "hi",
        "mr",
    ):

        print(
            f"{language.upper()} : "
            f"{stats[f'{language}_candidates']} "
            f"candidates → "
            f"{stats[f'{language}_final']} final"
        )

    print()
    print(
        "Output saved to:",
        OUTPUT_FILE,
    )


if __name__ == "__main__":
    main()