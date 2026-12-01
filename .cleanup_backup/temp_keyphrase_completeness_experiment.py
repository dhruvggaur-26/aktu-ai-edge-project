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

    # Key phrase should contain at least 2 words
    if len(words) < 2:
        return None

    # Avoid extremely long sentence fragments
    if len(words) > 6:
        return None

    # Sentence punctuation inside phrase
    if any(x in phrase for x in [".", "।", "?", "!"]):
        return None

    # Temporal noise
    lower_words = {w.lower() for w in words}

    if lower_words & TEMPORAL_WORDS[language]:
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
        "may", "might", "has", "have", "had", "said", "says"
    },

    "hi": {
        "कहा", "कहा है", "किया", "किया है", "करते हुए",
        "रहा है", "रही है", "रहे हैं", "दिया", "दिया है",
        "दी", "दीं", "करेंगे"
    },

    "mr": {
        "आहे", "आहेत", "होते", "केले", "केली", "सांगितले",
        "करण्यात", "यांनी", "यांना", "म्हणाले"
    }
}


def structural_filter(phrase, language):
    words = phrase.split()

    if not words:
        return False

    first = words[0].lower()
    last = " ".join(words[-2:]).lower()
    last_word = words[-1].lower()

    if first in BAD_STARTS[language]:
        return False

    if last_word in BAD_ENDS[language]:
        return False

    if last in BAD_ENDS[language]:
        return False

    # Editorial headline fragments
    if "–" in phrase or "—" in phrase:
        return False

    return True


# ============================================================
# YAKE CANDIDATE GENERATION
# ============================================================

def get_yake_candidates(text, language):
    all_candidates = []

    for ngram in NGRAM_SIZES:
        extractor = KeywordExtractor(
            lan=language,
            n=ngram,
            top=TOP_YAKE,
            dedup_lim=0.9,
            stopwords=STOPWORDS[language],
        )

        results = extractor.extract_keywords(text)

        for phrase, score in results:
            phrase = basic_filter(phrase, language)

            if phrase is None:
                continue

            if not structural_filter(phrase, language):
                continue

            all_candidates.append({
                "phrase": phrase,
                "yake_score": float(score),
                "ngram": ngram
            })

    # Remove exact duplicates
    unique = {}

    for item in all_candidates:
        key = item["phrase"].lower()

        if key not in unique or item["yake_score"] < unique[key]["yake_score"]:
            unique[key] = item

    return list(unique.values())


# ============================================================
# E5 SEMANTIC RANKING
# ============================================================

def rank_with_e5(text, candidates, model):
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

    similarities = util.cos_sim(query, passages)[0]

    ranked = []

    for candidate, similarity in zip(candidates, similarities):
        item = dict(candidate)
        item["e5_score"] = float(similarity)
        ranked.append(item)

    ranked.sort(
        key=lambda x: x["e5_score"],
        reverse=True
    )

    return ranked


# ============================================================
# PHRASE COMPLETENESS
# ============================================================

def completeness_score(phrase):
    words = phrase.split()

    score = 0.0

    # Prefer phrases with 3+ words slightly
    if len(words) >= 3:
        score += 0.10

    # Proper multiword phrase structure
    if len(words) == 2:
        score += 0.03

    # Avoid obvious title-only phrases
    lower = phrase.lower()

    title_only = {
        "minister",
        "prime minister",
        "vice president",
        "president of india",
        "union minister",
        "technology minister",
    }

    if lower in title_only:
        score -= 0.10

    return score


# ============================================================
# NESTED PHRASE REMOVAL
# ============================================================

def token_overlap(short_phrase, long_phrase):
    a = set(short_phrase.lower().split())
    b = set(long_phrase.lower().split())

    if not a or not b:
        return 0.0

    return len(a & b) / len(a)


def remove_nested_phrases(ranked_candidates):
    """
    If a shorter phrase is almost completely contained inside
    a longer phrase, remove the shorter one.

    Example:
        University Grants Commission
        University Grants
        Grants Commission

    Keep:
        University Grants Commission
    """

    selected = []

    # Start from strongest semantic candidates
    for candidate in ranked_candidates:
        phrase = candidate["phrase"]

        remove = False

        for existing in selected:
            existing_phrase = existing["phrase"]

            # Longer candidate already selected
            if len(existing_phrase.split()) <= len(phrase.split()):
                continue

            overlap = token_overlap(phrase, existing_phrase)

            if overlap >= 0.80:
                remove = True
                break

        if not remove:
            selected.append(candidate)

    return selected


# ============================================================
# FINAL SELECTION
# ============================================================

def final_selection(ranked_candidates):
    adjusted = []

    for item in ranked_candidates:
        score = item["e5_score"]
        score += completeness_score(item["phrase"])

        new_item = dict(item)
        new_item["final_score"] = score

        adjusted.append(new_item)

    adjusted.sort(
        key=lambda x: x["final_score"],
        reverse=True
    )

    # Nested phrase removal
    adjusted = remove_nested_phrases(adjusted)

    return adjusted[:FINAL_TOP_K]


# ============================================================
# LOAD DATA
# ============================================================

def load_records():
    records = []

    with DATASET.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line:
                records.append(json.loads(line))

    return records


# ============================================================
# MAIN
# ============================================================

def main():
    records = load_records()

    print(f"Loaded records: {len(records)}")

    random.seed(RANDOM_SEED)

    selected_records = []

    for language in ["en", "hi", "mr"]:
        lang_records = [
            r for r in records
            if r.get("Detected_Language") == language
        ]

        sample = random.sample(
            lang_records,
            SAMPLE_PER_LANGUAGE
        )

        selected_records.extend(sample)

    print(
        f"Sample: {len(selected_records)} records "
        f"(20 per language)"
    )

    print("\nLoading E5 model...")
    model = SentenceTransformer(MODEL_NAME)

    results = {
        "en": [],
        "hi": [],
        "mr": []
    }

    for index, record in enumerate(selected_records, start=1):

        language = record["Detected_Language"]
        text = record["Text"]

        candidates = get_yake_candidates(
            text,
            language
        )

        ranked = rank_with_e5(
            text,
            candidates,
            model
        )

        final = final_selection(ranked)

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

            print("\nID:", item["id"])

            print("\nTEXT:")
            print(item["text"][:500])

            print("\nFINAL KEY PHRASES:")

            for rank, phrase in enumerate(
                item["final"],
                start=1
            ):
                print(
                    f"{rank}. {phrase['phrase']}"
                    f" | E5={phrase['e5_score']:.4f}"
                    f" | Final={phrase['final_score']:.4f}"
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

    for language in ["en", "hi", "mr"]:

        candidate_count = sum(
            len(x["candidates"])
            for x in results[language]
        )

        final_count = sum(
            len(x["final"])
            for x in results[language]
        )

        total_candidates += candidate_count
        total_final += final_count

        print(
            f"{language.upper()} : "
            f"{candidate_count} candidates → "
            f"{final_count} final"
        )

    print(f"\nTOTAL candidates : {total_candidates}")
    print(f"TOTAL final      : {total_final}")


if __name__ == "__main__":
    main()