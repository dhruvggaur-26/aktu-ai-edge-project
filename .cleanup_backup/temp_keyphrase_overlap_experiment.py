import json
import re
from pathlib import Path

import yake
import torch
from sentence_transformers import SentenceTransformer, util


DATA_PATH = Path("data/final/government_data_tokenized.jsonl")
MODEL_NAME = "intfloat/multilingual-e5-base"

SAMPLE_PER_LANG = 20
SEED = 42

TOP_K = 5
YAKE_TOP = 10

device = "cuda" if torch.cuda.is_available() else "cpu"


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


BLACKLIST = {
    "en": {
        "click", "description", "today", "yesterday"
    },
    "hi": {
        "चाहिए"
    },
    "mr": {
        "आहे", "केले", "सांगितले", "त्यांनी", "करण्यात",
        "आहेत", "होते", "यावेळी", "आले", "म्हणाले",
        "केली", "यांची", "दिली"
    },
}


BAD_STARTS = {
    "en": {
        "and", "but", "or", "because", "which", "who",
        "that", "said", "says", "has", "have", "will",
        "would", "can", "could", "should", "must",
        "to", "from", "with", "by", "in", "on"
    },
    "hi": {
        "और", "लेकिन", "जिसमें", "जिसके", "जिसकी", "उन्होंने",
        "यह", "इस", "इन", "उन", "उनके", "उनकी", "केवल",
        "तथा", "करने", "देने", "लेने", "रहने", "होने"
    },
    "mr": {
        "आणि", "परंतु", "त्यांनी", "यांनी", "ज्यांनी",
        "ज्याचे", "ज्यांच्या", "करण्यासाठी", "घेण्यासाठी",
        "होण्यासाठी", "असलेल्या"
    },
}


BAD_ENDS = {
    "en": {
        "and", "or", "but", "to", "of", "for", "with",
        "from", "in", "on", "by", "who", "which",
        "that", "has", "have", "will", "can", "could",
        "should", "must", "said", "says"
    },
    "hi": {
        "और", "लेकिन", "के", "की", "का", "से", "में", "पर",
        "को", "ने", "लिए", "तथा", "करने", "देने", "लेने",
        "होने", "रहने", "वाला", "वाली", "वाले"
    },
    "mr": {
        "आणि", "च्या", "चे", "ची", "ने", "ला", "ली", "ले",
        "साठी", "मध्ये", "वर", "यांनी", "यांना", "यांच्या",
        "असलेले", "असलेल्या", "करणे", "घेणे"
    },
}


def normalize_phrase(text):
    text = text.replace("\u200c", "")
    text = text.replace("\u200d", "")
    text = re.sub(r"\s+", " ", text).strip()

    # Remove punctuation from boundaries only
    text = re.sub(r"^[^\w\u0900-\u097F]+", "", text)
    text = re.sub(r"[^\w\u0900-\u097F]+$", "", text)

    return text.strip()


def has_sentence_punctuation(text):
    return bool(re.search(r"[.!?;:।॥…]", text))


def is_temporal_phrase(text, lang):
    lower = text.lower()

    temporal = {
        "en": {
            "today", "yesterday", "tomorrow",
            "monday", "tuesday", "wednesday",
            "thursday", "friday", "saturday", "sunday",
            "january", "february", "march", "april",
            "may", "june", "july", "august",
            "september", "october", "november", "december"
        },
        "hi": {
            "आज", "कल", "सोमवार", "मंगलवार", "बुधवार",
            "गुरुवार", "शुक्रवार", "शनिवार", "रविवार"
        },
        "mr": {
            "आज", "उद्या", "काल", "सोमवारी", "मंगळवारी",
            "बुधवारी", "गुरुवारी", "शुक्रवारी", "शनिवारी",
            "रविवारी"
        }
    }

    return any(w in lower.split() for w in temporal.get(lang, set()))


def basic_filter(phrase, lang):
    phrase = normalize_phrase(phrase)

    if not phrase:
        return None

    words = phrase.split()

    if len(words) < 2:
        return None

    if len(words) > 6:
        return None

    if has_sentence_punctuation(phrase):
        return None

    if is_temporal_phrase(phrase, lang):
        return None

    lower_words = [w.lower() for w in words]

    if lower_words[0] in STOPWORDS.get(lang, set()):
        return None

    if lower_words[0] in BAD_STARTS.get(lang, set()):
        return None

    if lower_words[-1] in BAD_ENDS.get(lang, set()):
        return None

    if any(w.lower() in BLACKLIST.get(lang, set()) for w in words):
        return None

    return phrase


def structural_filter(phrase, lang):
    words = phrase.split()
    lower = [w.lower() for w in words]

    # Reject obvious sentence-like constructions
    if lang == "en":
        bad_patterns = [
            ("said",),
            ("said", "india"),
            ("will",),
            ("can",),
            ("could",),
            ("should",),
            ("must",),
            ("highlighted",),
            ("visit",),
            ("purchase",),
            ("provide",),
            ("procure",),
        ]

        for pattern in bad_patterns:
            if tuple(lower[:len(pattern)]) == pattern:
                return None

        # Verb in middle followed by likely object/context
        if any(w in {"said", "highlighted", "visited", "visit",
                     "provide", "procure", "purchase", "distribute"}
               for w in lower):
            return None

    elif lang == "hi":
        if any(w in lower for w in {
            "कहा", "कहा।", "बताया", "बताते", "करेंगे",
            "करने", "देने", "मिलेगा", "मिलेगी", "हुआ",
            "हुई", "हुए", "रहा", "रही", "रहे"
        }):
            # Don't reject if it looks like a strong noun phrase
            if len(words) >= 3:
                return None

    elif lang == "mr":
        if any(w in lower for w in {
            "सांगितले", "म्हणाले", "कराव्यात", "उभारली",
            "घेण्याची", "होते", "आहेत", "आहे"
        }):
            return None

    return phrase


def token_set(text):
    return set(text.lower().split())


def overlap_ratio(a, b):
    """
    Measures how much of the shorter phrase is covered
    by the longer phrase.
    """
    ta = token_set(a)
    tb = token_set(b)

    if not ta or not tb:
        return 0.0

    shorter = min(len(ta), len(tb))
    return len(ta & tb) / shorter


def phrase_length_bonus(phrase):
    """
    Very small preference for complete multi-word phrases.
    This is deliberately weak so length does not dominate E5.
    """
    n = len(phrase.split())

    if n >= 4:
        return 0.012
    if n == 3:
        return 0.008
    return 0.0


def select_diverse(candidates, top_k=5):
    """
    Greedy selection:
    - highest semantic score first
    - suppress heavily overlapping phrases
    - retain diversity
    """
    ranked = sorted(
        candidates,
        key=lambda x: x["score"],
        reverse=True
    )

    selected = []

    for candidate in ranked:
        if len(selected) >= top_k:
            break

        phrase = candidate["phrase"]

        too_redundant = False

        for chosen in selected:
            overlap = overlap_ratio(
                phrase,
                chosen["phrase"]
            )

            # If one phrase almost completely contains the other,
            # treat them as redundant.
            if overlap >= 0.75:
                too_redundant = True
                break

        if not too_redundant:
            selected.append(candidate)

    return selected


def extract_yake_candidates(text, lang):
    all_candidates = []

    for ngram in [2, 3]:
        extractor = yake.KeywordExtractor(
            lan=lang,
            n=ngram,
            top=YAKE_TOP,
            dedupLim=0.9
        )

        results = extractor.extract_keywords(text)

        for phrase, yake_score in results:
            phrase = basic_filter(phrase, lang)

            if phrase is None:
                continue

            phrase = structural_filter(phrase, lang)

            if phrase is None:
                continue

            all_candidates.append({
                "phrase": phrase,
                "yake_score": float(yake_score),
                "ngram": ngram
            })

    # Deduplicate exact phrases
    unique = {}

    for item in all_candidates:
        key = item["phrase"].lower()

        if key not in unique:
            unique[key] = item
        else:
            # Keep lower YAKE score
            if item["yake_score"] < unique[key]["yake_score"]:
                unique[key] = item

    return list(unique.values())


def load_records():
    records = []

    with DATA_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line:
                records.append(json.loads(line))

    return records


def make_sample(records):
    by_lang = {}

    for record in records:
        lang = record.get("Detected_Language")

        if lang in {"en", "hi", "mr"}:
            by_lang.setdefault(lang, []).append(record)

    sample = []

    for lang in ["en", "hi", "mr"]:
        items = by_lang[lang]

        # deterministic sample
        items = sorted(
            items,
            key=lambda x: str(x.get("ID", ""))
        )

        sample.extend(items[:SAMPLE_PER_LANG])

    return sample


print(f"Loaded records: {len(load_records())}")
records = load_records()
sample = make_sample(records)

print(
    f"Sample: {len(sample)} records "
    f"({SAMPLE_PER_LANG} per language)"
)

print("\nLoading E5 model...")
model = SentenceTransformer(
    MODEL_NAME,
    device=device
)


current_lang = None
lang_stats = {
    "en": {"candidates": 0, "final": 0},
    "hi": {"candidates": 0, "final": 0},
    "mr": {"candidates": 0, "final": 0},
}


for record in sample:

    lang = record["Detected_Language"]
    text = record["Text"]

    if lang != current_lang:
        current_lang = lang

        print("\n" + "=" * 70)
        print(lang.upper())
        print("=" * 70)

    candidates = extract_yake_candidates(text, lang)

    if not candidates:
        print(f"\nID: {record.get('ID')}")
        print("NO CANDIDATES")
        continue

    phrases = [c["phrase"] for c in candidates]

    # E5 passage embedding
    doc_embedding = model.encode(
        "passage: " + text,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    phrase_embeddings = model.encode(
        ["query: " + p for p in phrases],
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    similarities = util.cos_sim(
        phrase_embeddings,
        doc_embedding
    ).squeeze(1)

    scored = []

    for candidate, similarity in zip(
        candidates,
        similarities.tolist()
    ):
        semantic_score = float(similarity)

        final_score = (
            semantic_score
            + phrase_length_bonus(candidate["phrase"])
        )

        scored.append({
            "phrase": candidate["phrase"],
            "yake_score": candidate["yake_score"],
            "semantic_score": semantic_score,
            "score": final_score
        })

    # Select diverse final phrases
    final = select_diverse(
        scored,
        top_k=TOP_K
    )

    lang_stats[lang]["candidates"] += len(candidates)
    lang_stats[lang]["final"] += len(final)

    print(f"\nID: {record.get('ID')}")
    print("\nFINAL KEY PHRASES:")

    for i, item in enumerate(final, 1):
        print(
            f"{i}. {item['phrase']} "
            f"| E5={item['semantic_score']:.4f} "
            f"| Score={item['score']:.4f}"
        )


print("\n" + "=" * 70)
print("EXPERIMENT SUMMARY")
print("=" * 70)

for lang in ["en", "hi", "mr"]:
    print(
        f"{lang.upper()} : "
        f"{lang_stats[lang]['candidates']} candidates → "
        f"{lang_stats[lang]['final']} final"
    )

total_candidates = sum(
    x["candidates"] for x in lang_stats.values()
)

total_final = sum(
    x["final"] for x in lang_stats.values()
)

print(f"\nTOTAL candidates : {total_candidates}")
print(f"TOTAL final      : {total_final}")