import json
import random
import re
from pathlib import Path

from yake import KeywordExtractor
from sentence_transformers import SentenceTransformer, util


# ============================================================
# CONFIG
# ============================================================

DATASET = Path("data/final/government_data_tokenized.jsonl")
MODEL_NAME = "intfloat/multilingual-e5-base"

SAMPLE_PER_LANGUAGE = 20
RANDOM_SEED = 42

TOP_YAKE = 10
NGRAM_SIZES = [2, 3]
FINAL_TOP_K = 5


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
    }
}


# ============================================================
# NORMALIZATION
# ============================================================

PUNCTUATION = ".,!?;:'\"()[]{}<>।,॥:;!?\"'“”‘’…"


def normalize_phrase(text):
    text = text.strip()
    text = text.strip(PUNCTUATION)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ============================================================
# BASIC FILTER
# ============================================================

TEMPORAL_WORDS = {
    "en": {"today", "yesterday", "tomorrow"},
    "hi": {"आज", "कल"},
    "mr": {"आज", "काल"}
}


def basic_filter(phrase, language):
    phrase = normalize_phrase(phrase)

    if not phrase:
        return None

    words = phrase.split()

    if len(words) < 2:
        return None

    if len(words) > 6:
        return None

    if any(x in phrase for x in [".", "।", "?", "!"]):
        return None

    if {w.lower() for w in words} & TEMPORAL_WORDS[language]:
        return None

    return phrase


# ============================================================
# STRUCTURAL FILTER
# ============================================================

BAD_STARTS = {
    "en": {
        "will", "would", "can", "could", "should", "must",
        "has", "have", "had", "may", "might"
    },
    "hi": {
        "आगे", "इसे", "उनसे", "जिसमें", "जिनमें", "साथ",
        "वाले", "वाली", "वाला", "हुए", "हुई", "हुआ"
    },
    "mr": {
        "असल्याचे", "घेण्याची", "कराव्यात", "करण्यात",
        "यांनी", "यांना", "यांची", "ज्यांनी"
    }
}


BAD_ENDS = {
    "en": {
        "will", "would", "can", "could", "should", "must",
        "may", "might", "has", "have", "had", "said", "says",
        "provide", "providing", "highlighted", "distribute",
        "visit", "purchase"
    },
    "hi": {
        "कहा", "कहा है", "किया", "किया है", "करते हुए",
        "रहा है", "रही है", "रहे हैं", "दिया", "दिया है",
        "दी", "दीं", "करेंगे", "बदल", "बदल रहा", "बनाते",
        "रहने"
    },
    "mr": {
        "आहे", "आहेत", "होते", "केले", "केली", "सांगितले",
        "करण्यात", "यांनी", "यांना", "म्हणाले", "उभारली",
        "राखावी", "दुमदुमले", "शिका", "करा"
    }
}


def structural_filter(phrase, language):
    words = phrase.split()

    if not words:
        return False

    first = words[0].lower()
    last_word = words[-1].lower()
    last_two = " ".join(words[-2:]).lower()

    if first in BAD_STARTS[language]:
        return False

    if last_word in BAD_ENDS[language]:
        return False

    if last_two in BAD_ENDS[language]:
        return False

    # Editorial headline fragments
    if "–" in phrase or "—" in phrase:
        return False

    return True


# ============================================================
# YAKE
# ============================================================

def get_candidates(text, language):
    candidates = {}

    for ngram in NGRAM_SIZES:
        extractor = KeywordExtractor(
            lan=language,
            n=ngram,
            top=TOP_YAKE,
            dedup_lim=0.9,
            stopwords=STOPWORDS[language]
        )

        for phrase, yake_score in extractor.extract_keywords(text):

            phrase = basic_filter(phrase, language)

            if phrase is None:
                continue

            if not structural_filter(phrase, language):
                continue

            key = phrase.lower()

            if (
                key not in candidates
                or yake_score < candidates[key]["yake_score"]
            ):
                candidates[key] = {
                    "phrase": phrase,
                    "yake_score": float(yake_score)
                }

    return list(candidates.values())


# ============================================================
# E5
# ============================================================

def rank_e5(text, candidates, model):
    if not candidates:
        return []

    query = model.encode(
        "query: " + text,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    phrases = [x["phrase"] for x in candidates]

    passages = model.encode(
        ["passage: " + p for p in phrases],
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    scores = util.cos_sim(query, passages)[0]

    ranked = []

    for item, score in zip(candidates, scores):
        new_item = dict(item)
        new_item["e5_score"] = float(score)
        ranked.append(new_item)

    ranked.sort(
        key=lambda x: x["e5_score"],
        reverse=True
    )

    return ranked


# ============================================================
# PHRASE FAMILY NORMALIZATION
# ============================================================

TITLE_PREFIXES = {
    "en": [
        "prime minister ",
        "vice president ",
        "vice-president ",
        "union minister ",
        "minister ",
        "president ",
        "governor ",
        "shri "
    ],
    "hi": [
        "प्रधानमंत्री ",
        "केंद्रीय मंत्री ",
        "मंत्री ",
        "राष्ट्रपति ",
        "राज्यपाल ",
        "श्री ",
        "पीएम "
    ],
    "mr": [
        "राज्यपाल ",
        "राष्ट्रपती ",
        "मंत्री ",
        "श्री "
    ]
}


def family_text(phrase, language):
    text = phrase.lower().strip()

    changed = True

    while changed:
        changed = False

        for prefix in TITLE_PREFIXES[language]:
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
                changed = True
                break

    return text


def token_jaccard(a, b):
    a = set(a.lower().split())
    b = set(b.lower().split())

    if not a or not b:
        return 0.0

    return len(a & b) / len(a | b)


# ============================================================
# FAMILY GROUPING
# ============================================================

def group_phrase_families(ranked, language):
    families = []

    for item in ranked:

        phrase = item["phrase"]
        normalized = family_text(phrase, language)

        placed = False

        for family in families:

            family_normalized = family["normalized"]

            # Same normalized phrase
            if normalized == family_normalized:
                family["members"].append(item)
                placed = True
                break

            # High token similarity
            similarity = token_jaccard(
                normalized,
                family_normalized
            )

            if similarity >= 0.60:
                family["members"].append(item)
                placed = True
                break

        if not placed:
            families.append({
                "normalized": normalized,
                "members": [item]
            })

    return families


# ============================================================
# FAMILY REPRESENTATIVE SELECTION
# ============================================================

def select_family_representative(family):
    members = family["members"]

    def representative_score(item):

        phrase = item["phrase"]
        words = phrase.split()

        score = item["e5_score"]

        # Prefer a slightly longer phrase only when
        # semantic score is close.
        length_bonus = min(len(words), 5) * 0.01

        # Avoid title-only phrases.
        title_only = {
            "minister",
            "prime minister",
            "vice president",
            "president",
            "governor",
            "प्रधानमंत्री",
            "मंत्री",
            "राष्ट्रपति",
            "राज्यपाल",
            "श्री"
        }

        if phrase.lower() in title_only:
            length_bonus -= 0.15

        return score + length_bonus

    return max(
        members,
        key=representative_score
    )


# ============================================================
# FINAL SELECTION
# ============================================================

def final_selection(ranked, language):

    families = group_phrase_families(
        ranked,
        language
    )

    representatives = []

    for family in families:

        representative = select_family_representative(
            family
        )

        representatives.append({
            **representative,
            "family_size": len(family["members"]),
            "family_members": [
                x["phrase"]
                for x in family["members"]
            ]
        })

    representatives.sort(
        key=lambda x: x["e5_score"],
        reverse=True
    )

    return representatives[:FINAL_TOP_K]


# ============================================================
# LOAD DATA
# ============================================================

def load_records():

    records = []

    with DATASET.open(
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


# ============================================================
# MAIN
# ============================================================

def main():

    records = load_records()

    print(
        f"Loaded records: {len(records)}"
    )

    random.seed(RANDOM_SEED)

    selected = []

    for language in ["en", "hi", "mr"]:

        lang_records = [
            r for r in records
            if r.get("Detected_Language") == language
        ]

        selected.extend(
            random.sample(
                lang_records,
                SAMPLE_PER_LANGUAGE
            )
        )

    print(
        f"Sample: {len(selected)} records "
        f"(20 per language)"
    )

    print("\nLoading E5 model...")

    model = SentenceTransformer(
        MODEL_NAME
    )

    results = {
        "en": [],
        "hi": [],
        "mr": []
    }

    for record in selected:

        language = record[
            "Detected_Language"
        ]

        text = record["Text"]

        candidates = get_candidates(
            text,
            language
        )

        ranked = rank_e5(
            text,
            candidates,
            model
        )

        final = final_selection(
            ranked,
            language
        )

        results[language].append({
            "id": record.get("ID"),
            "text": text,
            "candidates": ranked,
            "final": final
        })

    # ========================================================
    # DISPLAY
    # ========================================================

    for language in ["en", "hi", "mr"]:

        print("\n" + "=" * 70)
        print(language.upper())
        print("=" * 70)

        for item in results[language]:

            print(
                "\nID:",
                item["id"]
            )

            print(
                "\nFINAL KEY PHRASES:"
            )

            for rank, phrase in enumerate(
                item["final"],
                start=1
            ):

                print(
                    f"{rank}. "
                    f"{phrase['phrase']}"
                    f" | E5={phrase['e5_score']:.4f}"
                    f" | Family={phrase['family_size']}"
                    f" | Members={phrase['family_members']}"
                )

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\n")
    print("=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)

    total_candidates = 0
    total_final = 0
    total_families = 0

    for language in ["en", "hi", "mr"]:

        candidate_count = sum(
            len(x["candidates"])
            for x in results[language]
        )

        final_count = sum(
            len(x["final"])
            for x in results[language]
        )

        family_count = sum(
            len({
                family["family_members"][0]
                for family in x["final"]
            })
            for x in results[language]
        )

        total_candidates += candidate_count
        total_final += final_count
        total_families += family_count

        print(
            f"{language.upper()} : "
            f"{candidate_count} candidates → "
            f"{final_count} final"
        )

    print(
        f"\nTOTAL candidates : {total_candidates}"
    )

    print(
        f"TOTAL final      : {total_final}"
    )


if __name__ == "__main__":
    main()