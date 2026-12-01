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


BLACKLIST = {
    "en": {"click", "description", "today", "yesterday"},
    "hi": {"चाहिए"},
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


# Words that are strongly associated with sentence/action fragments.
# These are deliberately conservative.
EN_VERB_MARKERS = {
    "said", "says", "proposes", "proposed", "highlighted",
    "highlights", "visited", "visit", "procure", "procured",
    "purchase", "purchased", "provide", "provides",
    "provided", "distribute", "distributed", "will",
    "can", "could", "should", "must", "offers", "offer",
    "promote", "promotes", "support", "supports",
    "conduct", "conducts", "ensure", "ensures"
}

HI_VERB_MARKERS = {
    "कहा", "कहते", "बताया", "बताते", "बताई", "बताया",
    "करेंगे", "करेगा", "करती", "करते", "करने",
    "देने", "देता", "देती", "देते", "मिलेगा",
    "मिलेगी", "मिलेंगे", "हुआ", "हुई", "हुए",
    "रहा", "रही", "रहे", "रखना", "रखा",
    "जारी", "प्रदान", "शामिल", "व्यक्त"
}

MR_VERB_MARKERS = {
    "सांगितले", "म्हणाले", "कराव्यात", "उभारली",
    "घेण्याची", "होते", "आहेत", "आहे", "आली",
    "आले", "केले", "करण्यात", "घेऊन", "दिले",
    "दिली", "संपन्न", "उभारण्यात"
}


def normalize_phrase(text):
    text = text.replace("\u200c", "")
    text = text.replace("\u200d", "")
    text = re.sub(r"\s+", " ", text).strip()

    text = re.sub(r"^[^\w\u0900-\u097F]+", "", text)
    text = re.sub(r"[^\w\u0900-\u097F]+$", "", text)

    return text.strip()


def has_sentence_punctuation(text):
    return bool(re.search(r"[.!?;:।॥…]", text))


def basic_filter(phrase, lang):
    phrase = normalize_phrase(phrase)

    if not phrase:
        return None

    words = phrase.split()

    if len(words) < 2 or len(words) > 6:
        return None

    if has_sentence_punctuation(phrase):
        return None

    lower = [w.lower() for w in words]

    if lower[0] in STOPWORDS.get(lang, set()):
        return None

    if lower[0] in BAD_STARTS.get(lang, set()):
        return None

    if lower[-1] in BAD_ENDS.get(lang, set()):
        return None

    if any(w in BLACKLIST.get(lang, set()) for w in lower):
        return None

    return phrase


def grammar_filter(phrase, lang):
    """
    Lightweight grammatical-pattern filter.
    This is NOT POS tagging.
    It uses conservative lexical patterns to remove
    sentence/action fragments while preserving noun phrases.
    """

    words = phrase.split()
    lower = [w.lower() for w in words]

    if lang == "en":

        # Any obvious finite/action verb inside the phrase
        # is suspicious for a keyphrase.
        if any(w in EN_VERB_MARKERS for w in lower):
            return None

        # Pronoun-like / sentence-like constructions
        if any(w in {
            "who", "which", "that", "they", "he", "she",
            "we", "you", "their", "his", "her"
        } for w in lower):
            return None

        # Auxiliary/modal + phrase pattern
        if any(w in {"will", "can", "could", "should", "must"}
               for w in lower):
            return None

    elif lang == "hi":

        if any(w in HI_VERB_MARKERS for w in lower):
            return None

        # Sentence-oriented pronouns
        if any(w in {
            "उन्होंने", "यह", "इससे", "उनके", "उनकी",
            "उन्हें", "जिसे", "जिसमें", "जिनमें"
        } for w in lower):
            return None

    elif lang == "mr":

        if any(w in MR_VERB_MARKERS for w in lower):
            return None

        if any(w in {
            "त्यांनी", "यांनी", "ज्यांनी", "ज्यांच्या",
            "ज्याचे", "त्यांच्या"
        } for w in lower):
            return None

    return phrase


def extract_candidates(text, lang):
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

            phrase = grammar_filter(phrase, lang)

            if phrase is None:
                continue

            candidates.append({
                "phrase": phrase,
                "yake_score": float(yake_score),
                "ngram": ngram
            })

    # Exact deduplication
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


def select_diverse(scored, top_k=5):
    ranked = sorted(
        scored,
        key=lambda x: x["semantic_score"],
        reverse=True
    )

    selected = []

    for candidate in ranked:

        if len(selected) >= top_k:
            break

        redundant = False

        for chosen in selected:

            if overlap_ratio(
                candidate["phrase"],
                chosen["phrase"]
            ) >= 0.75:
                redundant = True
                break

        if not redundant:
            selected.append(candidate)

    return selected


def load_records():
    records = []

    with DATA_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    return records


def make_sample(records):
    by_lang = {
        "en": [],
        "hi": [],
        "mr": []
    }

    for record in records:
        lang = record.get("Detected_Language")

        if lang in by_lang:
            by_lang[lang].append(record)

    sample = []

    for lang in ["en", "hi", "mr"]:
        items = sorted(
            by_lang[lang],
            key=lambda x: str(x.get("ID", ""))
        )

        sample.extend(items[:SAMPLE_PER_LANG])

    return sample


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

for record in make_sample(records):

    lang = record["Detected_Language"]
    text = record["Text"]

    if lang != current_lang:

        current_lang = lang

        print("\n" + "=" * 70)
        print(lang.upper())
        print("=" * 70)

    candidates = extract_candidates(text, lang)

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
        scored.append({
            "phrase": candidate["phrase"],
            "yake_score": candidate["yake_score"],
            "semantic_score": float(similarity)
        })

    final = select_diverse(
        scored,
        TOP_K
    )

    stats[lang]["candidates"] += len(candidates)
    stats[lang]["final"] += len(final)

    print(f"\nID: {record.get('ID')}")
    print("\nFINAL KEY PHRASES:")

    for i, item in enumerate(final, 1):
        print(
            f"{i}. {item['phrase']} "
            f"| E5={item['semantic_score']:.4f}"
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