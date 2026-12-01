import json
import re
from pathlib import Path

import yake
import torch
from sentence_transformers import SentenceTransformer, util


DATA_PATH = Path("data/final/government_data_tokenized.jsonl")
MODEL_NAME = "intfloat/multilingual-e5-base"

TOP_K = 5
YAKE_TOP = 10
SAMPLE_PER_LANG = 20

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


BAD_STARTS = {
    "en": {
        "and", "but", "or", "because", "which", "who",
        "that", "said", "says", "has", "have", "will",
        "would", "can", "could", "should", "must",
        "to", "from", "with", "by", "in", "on",
        "visit", "procure", "purchase", "provide"
    },
    "hi": {
        "और", "लेकिन", "जिसमें", "जिसके", "जिसकी",
        "उन्होंने", "यह", "इस", "इन", "उन", "उनके",
        "उनकी", "तथा", "करने", "देने", "लेने",
        "रहने", "होने", "बैठक", "साथ"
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
        "should", "must", "said", "says", "proposes"
    },
    "hi": {
        "और", "लेकिन", "के", "की", "का", "से", "में",
        "पर", "को", "ने", "लिए", "तथा", "करने",
        "देने", "लेने", "होने", "रहने", "वाला",
        "वाली", "वाले"
    },
    "mr": {
        "आणि", "च्या", "चे", "ची", "ने", "ला", "ली",
        "ले", "साठी", "मध्ये", "वर", "यांनी", "यांना",
        "यांच्या", "असलेले", "असलेल्या", "करणे", "घेणे"
    },
}


VERB_MARKERS = {
    "en": {
        "said", "says", "proposes", "proposed", "highlighted",
        "highlights", "visited", "visit", "procure", "procured",
        "purchase", "purchased", "provide", "provides",
        "provided", "distribute", "distributed", "will",
        "can", "could", "should", "must", "offers", "offer",
        "promote", "promotes", "support", "supports",
        "conduct", "conducts", "ensure", "ensures",
        "visit", "visited"
    },
    "hi": {
        "कहा", "कहते", "बताया", "बताते", "बताई",
        "करेंगे", "करेगा", "करती", "करते", "करने",
        "देने", "देता", "देती", "देते", "मिलेगा",
        "मिलेगी", "मिलेंगे", "हुआ", "हुई", "हुए",
        "रहा", "रही", "रहे", "जारी", "प्रदान",
        "शामिल", "व्यक्त", "बताया"
    },
    "mr": {
        "सांगितले", "म्हणाले", "कराव्यात", "उभारली",
        "घेण्याची", "होते", "आहेत", "आहे", "आली",
        "आले", "केले", "करण्यात", "घेऊन", "दिले",
        "दिली", "संपन्न", "उभारण्यात"
    },
}


TITLE_WORDS = {
    "en": {
        "minister", "president", "governor", "prime",
        "vice", "shri", "mr", "mrs", "ms", "dr",
        "chief", "secretary"
    },
    "hi": {
        "मंत्री", "प्रधानमंत्री", "राष्ट्रपति", "उपराष्ट्रपति",
        "राज्यपाल", "श्री", "डॉ", "मुख्यमंत्री"
    },
    "mr": {
        "मंत्री", "राज्यपाल", "राष्ट्रपती", "उपराष्ट्रपती",
        "श्री", "डॉ", "मुख्यमंत्री"
    },
}


def normalize(text):
    text = text.replace("\u200c", "")
    text = text.replace("\u200d", "")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^[^\w\u0900-\u097F]+", "", text)
    text = re.sub(r"[^\w\u0900-\u097F]+$", "", text)
    return text.strip()


def basic_filter(phrase, lang):
    phrase = normalize(phrase)

    if not phrase:
        return None

    words = phrase.split()

    if len(words) < 2 or len(words) > 6:
        return None

    if re.search(r"[.!?;:।॥…]", phrase):
        return None

    lower = [w.lower() for w in words]

    if lower[0] in STOPWORDS.get(lang, set()):
        return None

    if lower[0] in BAD_STARTS.get(lang, set()):
        return None

    if lower[-1] in BAD_ENDS.get(lang, set()):
        return None

    return phrase


def feature_scores(phrase, lang):
    words = phrase.split()
    lower = [w.lower() for w in words]

    # -------------------------------------------------
    # 1. Content-word ratio
    # -------------------------------------------------
    stop_count = sum(
        1 for w in lower
        if w in STOPWORDS.get(lang, set())
    )

    content_ratio = 1.0 - (
        stop_count / max(len(words), 1)
    )

    content_score = min(
        1.0,
        max(0.0, content_ratio)
    )

    # -------------------------------------------------
    # 2. Grammar / action score
    # -------------------------------------------------
    verb_count = sum(
        1 for w in lower
        if w in VERB_MARKERS.get(lang, set())
    )

    if verb_count == 0:
        grammar_score = 1.0
    elif verb_count == 1:
        grammar_score = 0.35
    else:
        grammar_score = 0.0

    # -------------------------------------------------
    # 3. Boundary score
    # -------------------------------------------------
    boundary_score = 1.0

    if lower[0] in BAD_STARTS.get(lang, set()):
        boundary_score -= 0.5

    if lower[-1] in BAD_ENDS.get(lang, set()):
        boundary_score -= 0.5

    boundary_score = max(0.0, boundary_score)

    # -------------------------------------------------
    # 4. Title-only / title-heavy penalty
    # -------------------------------------------------
    title_count = sum(
        1 for w in lower
        if w in TITLE_WORDS.get(lang, set())
    )

    if title_count == len(words):
        title_penalty = 0.40
    elif title_count >= 2 and len(words) <= 3:
        title_penalty = 0.15
    else:
        title_penalty = 0.0

    # -------------------------------------------------
    # 5. Length/completeness signal
    # -------------------------------------------------
    # Deliberately weak. Length alone must NOT decide.
    if len(words) == 2:
        length_score = 0.85
    elif len(words) == 3:
        length_score = 1.0
    elif len(words) == 4:
        length_score = 1.0
    else:
        length_score = 0.90

    return {
        "content": content_score,
        "grammar": grammar_score,
        "boundary": boundary_score,
        "title_penalty": title_penalty,
        "length": length_score,
    }


def candidate_generation(text, lang):
    candidates = []

    for ngram in [2, 3]:

        extractor = yake.KeywordExtractor(
            lan=lang,
            n=ngram,
            top=YAKE_TOP,
            dedupLim=0.9
        )

        for phrase, yake_score in extractor.extract_keywords(text):

            phrase = basic_filter(phrase, lang)

            if phrase is None:
                continue

            candidates.append({
                "phrase": phrase,
                "yake_score": float(yake_score),
                "ngram": ngram
            })

    # Exact dedup
    unique = {}

    for item in candidates:
        key = item["phrase"].lower()

        if key not in unique:
            unique[key] = item
        elif item["yake_score"] < unique[key]["yake_score"]:
            unique[key] = item

    return list(unique.values())


def overlap_ratio(a, b):
    a = set(a.lower().split())
    b = set(b.lower().split())

    if not a or not b:
        return 0.0

    return len(a & b) / min(len(a), len(b))


def redundancy_penalty(phrase, selected):
    """
    Soft redundancy penalty.
    Unlike previous experiments, this does not immediately delete
    the phrase.
    """
    if not selected:
        return 0.0

    max_overlap = max(
        (
            overlap_ratio(
                phrase,
                item["phrase"]
            )
            for item in selected
        ),
        default=0.0
    )

    if max_overlap >= 0.85:
        return 0.25

    if max_overlap >= 0.70:
        return 0.12

    if max_overlap >= 0.50:
        return 0.05

    return 0.0


def load_records():
    records = []

    with DATA_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    return records


def sample_records(records):
    by_lang = {
        "en": [],
        "hi": [],
        "mr": []
    }

    for record in records:
        lang = record.get("Detected_Language")

        if lang in by_lang:
            by_lang[lang].append(record)

    result = []

    for lang in ["en", "hi", "mr"]:

        items = sorted(
            by_lang[lang],
            key=lambda x: str(x.get("ID", ""))
        )

        result.extend(
            items[:SAMPLE_PER_LANG]
        )

    return result


records = load_records()

print(f"Loaded records: {len(records)}")
print(
    f"Sample: {SAMPLE_PER_LANG * 3} records "
    f"(20 per language)"
)

print("\nLoading E5 model...")

model = SentenceTransformer(
    MODEL_NAME,
    device=device
)


stats = {
    "en": {"candidates": 0, "final": 0},
    "hi": {"candidates": 0, "final": 0},
    "mr": {"candidates": 0, "final": 0},
}


current_lang = None


for record in sample_records(records):

    lang = record["Detected_Language"]
    text = record["Text"]

    if lang != current_lang:

        current_lang = lang

        print("\n" + "=" * 70)
        print(lang.upper())
        print("=" * 70)

    candidates = candidate_generation(
        text,
        lang
    )

    if not candidates:
        print(f"\nID: {record.get('ID')}")
        print("NO CANDIDATES")
        continue

    phrases = [
        c["phrase"]
        for c in candidates
    ]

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

        features = feature_scores(
            candidate["phrase"],
            lang
        )

        e5 = float(similarity)

        # ---------------------------------------------
        # Multi-signal score
        # ---------------------------------------------
        #
        # E5 is the main signal.
        # Other signals are deliberately smaller.
        #
        # This is an experiment, NOT final weights.
        #
        quality_score = (
            0.65 * e5
            + 0.15 * features["content"]
            + 0.10 * features["grammar"]
            + 0.05 * features["boundary"]
            + 0.05 * features["length"]
            - features["title_penalty"]
        )

        scored.append({
            "phrase": candidate["phrase"],
            "yake_score": candidate["yake_score"],
            "e5": e5,
            "features": features,
            "quality_score": quality_score
        })

    # First ranking
    scored.sort(
        key=lambda x: x["quality_score"],
        reverse=True
    )

    # Greedy selection with SOFT redundancy penalty
    selected = []

    for candidate in scored:

        if len(selected) >= TOP_K:
            break

        penalty = redundancy_penalty(
            candidate["phrase"],
            selected
        )

        candidate["redundancy_penalty"] = penalty

        candidate["final_score"] = (
            candidate["quality_score"]
            - penalty
        )

        # Re-check ranking dynamically
        if not selected:
            selected.append(candidate)
            continue

        if candidate["final_score"] <= 0:
            continue

        selected.append(candidate)

    # Sort final selection
    selected.sort(
        key=lambda x: x["final_score"],
        reverse=True
    )

    stats[lang]["candidates"] += len(candidates)
    stats[lang]["final"] += len(selected)

    print(f"\nID: {record.get('ID')}")
    print("\nFINAL KEY PHRASES:")

    for i, item in enumerate(selected, 1):

        f = item["features"]

        print(
            f"{i}. {item['phrase']}\n"
            f"   E5={item['e5']:.4f} | "
            f"Content={f['content']:.2f} | "
            f"Grammar={f['grammar']:.2f} | "
            f"Boundary={f['boundary']:.2f} | "
            f"Length={f['length']:.2f} | "
            f"TitlePenalty={f['title_penalty']:.2f} | "
            f"Redundancy={item.get('redundancy_penalty', 0):.2f} | "
            f"Final={item['final_score']:.4f}"
        )


print("\n" + "=" * 70)
print("EXPERIMENT SUMMARY")
print("=" * 70)

for lang in ["en", "hi", "mr"]:

    print(
        f"{lang.upper()} : "
        f"{stats[lang]['candidates']} candidates → "
        f"{stats[lang]['final']} final"
    )

total_candidates = sum(
    x["candidates"]
    for x in stats.values()
)

total_final = sum(
    x["final"]
    for x in stats.values()
)

print(f"\nTOTAL candidates : {total_candidates}")
print(f"TOTAL final      : {total_final}")