import json
import re
from pathlib import Path

import yake
import torch
from sentence_transformers import SentenceTransformer, util


DATA_PATH = Path("data/final/government_data_tokenized.jsonl")
MODEL_NAME = "intfloat/multilingual-e5-base"

SAMPLE_PER_LANG = 20
MAX_CANDIDATES = 20
TOP_K = 5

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
        "and", "but", "or", "because", "which", "who", "that",
        "said", "says", "has", "have", "will", "would", "can",
        "could", "should", "must", "to", "from", "with", "by",
        "in", "on", "visit", "visited", "procure", "purchase",
        "provide"
    },
    "hi": {
        "और", "लेकिन", "जिसमें", "जिसके", "जिसकी", "उन्होंने",
        "यह", "इस", "इन", "उन", "उनके", "उनकी", "तथा",
        "करने", "देने", "लेने", "रहने", "होने", "बैठक", "साथ",
        "सहित", "अंतर्गत"
    },
    "mr": {
        "आणि", "परंतु", "त्यांनी", "यांनी", "ज्यांनी",
        "ज्याचे", "ज्यांच्या", "करण्यासाठी", "घेण्यासाठी",
        "होण्यासाठी", "असलेल्या", "सहित"
    },
}


BAD_ENDS = {
    "en": {
        "and", "or", "but", "to", "of", "for", "with", "from",
        "in", "on", "by", "who", "which", "that", "has",
        "have", "will", "can", "could", "should", "must",
        "said", "says", "proposes"
    },
    "hi": {
        "और", "लेकिन", "के", "की", "का", "से", "में", "पर",
        "को", "ने", "लिए", "तथा", "करने", "देने", "लेने",
        "होने", "रहने", "वाला", "वाली", "वाले", "आधारित",
        "संबंधी", "श्री"
    },
    "mr": {
        "आणि", "च्या", "चे", "ची", "ने", "ला", "ली", "ले",
        "साठी", "मध्ये", "वर", "यांनी", "यांना", "यांच्या",
        "असलेले", "असलेल्या", "करणे", "घेणे"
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
        "launched", "launch", "introduced", "introduce"
    },
    "hi": {
        "कहा", "कहते", "बताया", "बताते", "बताई", "करेंगे",
        "करेगा", "करती", "करते", "करने", "देने", "देता",
        "देती", "देते", "मिलेगा", "मिलेगी", "मिलेंगे",
        "हुआ", "हुई", "हुए", "रहा", "रही", "रहे",
        "जारी", "प्रदान", "शामिल", "व्यक्त", "लॉन्च"
    },
    "mr": {
        "सांगितले", "म्हणाले", "कराव्यात", "उभारली",
        "घेण्याची", "होते", "आहेत", "आहे", "आली", "आले",
        "केले", "करण्यात", "घेऊन", "दिले", "दिली",
        "संपन्न", "उभारण्यात", "सांगितले"
    },
}


# ---------------------------------------------------------
# Text utilities
# ---------------------------------------------------------

def normalize(text):
    text = text.replace("\u200c", "")
    text = text.replace("\u200d", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_phrase(text):
    text = normalize(text)

    # Remove quotation-like boundary characters
    text = re.sub(
        r"^[\"'“”‘’‘’`]+|[\"'“”‘’‘’`]+$",
        "",
        text
    )

    # Remove leading/trailing punctuation
    text = re.sub(
        r"^[^\w\u0900-\u097F]+",
        "",
        text
    )

    text = re.sub(
        r"[^\w\u0900-\u097F]+$",
        "",
        text
    )

    return text.strip()


def basic_filter(phrase, lang):

    phrase = clean_phrase(phrase)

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


# ---------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------

def split_sentences(text, lang):

    # Government text contains mixed punctuation.
    # Keep splitting conservative.

    parts = re.split(
        r"(?<=[.!?।॥])\s+",
        text
    )

    parts = [
        normalize(x)
        for x in parts
        if normalize(x)
    ]

    return parts


# ---------------------------------------------------------
# Locate candidate inside sentence
# ---------------------------------------------------------

def find_sentence_context(text, phrase, lang):

    sentences = split_sentences(text, lang)

    phrase_lower = phrase.lower()

    for sentence in sentences:

        if phrase_lower in sentence.lower():

            return sentence

    # Fallback:
    # YAKE can slightly normalize punctuation.
    # Search by token sequence.

    phrase_tokens = phrase_lower.split()

    for sentence in sentences:

        sentence_tokens = sentence.lower().split()

        if len(phrase_tokens) > len(sentence_tokens):
            continue

        for i in range(
            len(sentence_tokens) - len(phrase_tokens) + 1
        ):

            window = sentence_tokens[
                i:i + len(phrase_tokens)
            ]

            if window == phrase_tokens:
                return sentence

    return None


# ---------------------------------------------------------
# Context extraction
# ---------------------------------------------------------

def get_context_parts(sentence, phrase):

    if sentence is None:
        return None, None, None

    lower_sentence = sentence.lower()
    lower_phrase = phrase.lower()

    start = lower_sentence.find(lower_phrase)

    if start < 0:
        return None, None, sentence

    end = start + len(phrase)

    left = sentence[:start].strip()
    right = sentence[end:].strip()

    return left, right, sentence


# ---------------------------------------------------------
# Context-aware quality signals
# ---------------------------------------------------------

def context_features(
    phrase,
    sentence,
    left,
    right,
    lang
):

    words = phrase.split()
    lower = [w.lower() for w in words]

    score = 0.0

    # -----------------------------------------------------
    # A. Candidate must actually exist in a sentence
    # -----------------------------------------------------

    if sentence is not None:
        boundary_presence = 1.0
    else:
        boundary_presence = 0.0

    # -----------------------------------------------------
    # B. Phrase should not begin with obvious function words
    # -----------------------------------------------------

    boundary_score = 1.0

    if lower[0] in BAD_STARTS.get(lang, set()):
        boundary_score -= 0.6

    if lower[-1] in BAD_ENDS.get(lang, set()):
        boundary_score -= 0.6

    boundary_score = max(
        0.0,
        boundary_score
    )

    # -----------------------------------------------------
    # C. Action fragment detection
    # -----------------------------------------------------

    verb_count = sum(
        1
        for word in lower
        if word in VERB_MARKERS.get(lang, set())
    )

    if verb_count == 0:
        action_score = 1.0

    elif verb_count == 1:
        action_score = 0.45

    else:
        action_score = 0.0

    # -----------------------------------------------------
    # D. Context continuation
    #
    # If the phrase starts/ends in the middle of a clause,
    # we penalize obvious sentence continuation markers.
    # -----------------------------------------------------

    continuation_penalty = 0.0

    if right:

        right_words = right.split()

        if right_words:

            first_right = right_words[0].lower()

            continuation_words = {
                "was", "were", "is", "are", "will",
                "would", "has", "have", "had", "and",
                "or", "to", "for", "with", "by",
                "which", "that", "who", "said",
                "किया", "किया।", "है", "हैं",
                "था", "थे", "और", "तथा",
                "ने", "को", "से", "में",
                "आहे", "आहेत", "आणि", "यांनी"
            }

            if first_right in continuation_words:
                continuation_penalty += 0.15

    # -----------------------------------------------------
    # E. Phrase ending quality
    #
    # Weak endings are more likely to be fragments.
    # -----------------------------------------------------

    ending_penalty = 0.0

    if lower[-1] in {
        "said", "says", "will", "can", "could",
        "should", "must", "provide", "provides",
        "किया", "करने", "देने", "होने",
        "आहे", "आहेत", "करण्यात", "घेणे"
    }:
        ending_penalty += 0.25

    # -----------------------------------------------------
    # F. Content ratio
    # -----------------------------------------------------

    stop_count = sum(
        1
        for word in lower
        if word in STOPWORDS.get(lang, set())
    )

    content_ratio = 1 - (
        stop_count / max(len(words), 1)
    )

    # -----------------------------------------------------
    # G. Sentence position
    #
    # We do NOT assume beginning/end is always better.
    # This is only a tiny signal.
    # -----------------------------------------------------

    position_score = 0.5

    if sentence:

        sentence_lower = sentence.lower()
        phrase_lower = phrase.lower()

        pos = sentence_lower.find(
            phrase_lower
        )

        if pos == 0:
            position_score = 0.8

        elif pos >= 0 and (
            pos + len(phrase)
            >= len(sentence) - 1
        ):
            position_score = 0.8

        else:
            position_score = 0.6

    # -----------------------------------------------------
    # Final context quality
    # -----------------------------------------------------

    context_score = (
        0.30 * boundary_presence
        + 0.25 * boundary_score
        + 0.20 * action_score
        + 0.10 * position_score
        + 0.15 * content_ratio
        - continuation_penalty
        - ending_penalty
    )

    context_score = max(
        0.0,
        min(1.0, context_score)
    )

    return {
        "boundary_presence": boundary_presence,
        "boundary": boundary_score,
        "action": action_score,
        "position": position_score,
        "content": content_ratio,
        "continuation_penalty": continuation_penalty,
        "ending_penalty": ending_penalty,
        "context_score": context_score,
    }


# ---------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------

def generate_candidates(text, lang):

    candidates = []

    for ngram in [2, 3]:

        extractor = yake.KeywordExtractor(
            lan=lang,
            n=ngram,
            top=10,
            dedupLim=0.9
        )

        for phrase, yake_score in (
            extractor.extract_keywords(text)
        ):

            phrase = basic_filter(
                phrase,
                lang
            )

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

        elif (
            item["yake_score"]
            < unique[key]["yake_score"]
        ):
            unique[key] = item

    return list(unique.values())


# ---------------------------------------------------------
# Redundancy
# ---------------------------------------------------------

def token_overlap(a, b):

    a_tokens = set(
        a.lower().split()
    )

    b_tokens = set(
        b.lower().split()
    )

    if not a_tokens or not b_tokens:
        return 0.0

    return (
        len(a_tokens & b_tokens)
        /
        min(
            len(a_tokens),
            len(b_tokens)
        )
    )


def redundancy_penalty(
    phrase,
    selected
):

    if not selected:
        return 0.0

    maximum = max(
        (
            token_overlap(
                phrase,
                item["phrase"]
            )
            for item in selected
        ),
        default=0.0
    )

    if maximum >= 0.85:
        return 0.25

    if maximum >= 0.70:
        return 0.10

    if maximum >= 0.50:
        return 0.04

    return 0.0


# ---------------------------------------------------------
# Data
# ---------------------------------------------------------

def load_records():

    records = []

    with DATA_PATH.open(
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            if line.strip():

                records.append(
                    json.loads(line)
                )

    return records


def sample_records(records):

    groups = {
        "en": [],
        "hi": [],
        "mr": []
    }

    for record in records:

        lang = record.get(
            "Detected_Language"
        )

        if lang in groups:

            groups[lang].append(
                record
            )

    result = []

    for lang in ["en", "hi", "mr"]:

        result.extend(
            sorted(
                groups[lang],
                key=lambda x: str(
                    x.get("ID", "")
                )
            )[:SAMPLE_PER_LANG]
        )

    return result


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

records = load_records()

print(
    f"Loaded records: {len(records)}"
)

print(
    f"Sample: {SAMPLE_PER_LANG * 3} "
    f"records (20 per language)"
)

print("\nLoading E5 model...")

model = SentenceTransformer(
    MODEL_NAME,
    device=device
)


stats = {
    "en": {
        "candidates": 0,
        "final": 0
    },
    "hi": {
        "candidates": 0,
        "final": 0
    },
    "mr": {
        "candidates": 0,
        "final": 0
    }
}


for record in sample_records(records):

    lang = record[
        "Detected_Language"
    ]

    text = record["Text"]

    candidates = generate_candidates(
        text,
        lang
    )

    if not candidates:
        continue

    stats[lang][
        "candidates"
    ] += len(candidates)

    # -----------------------------------------------------
    # Limit candidates before embedding
    # -----------------------------------------------------

    candidates = sorted(
        candidates,
        key=lambda x: x["yake_score"]
    )[:MAX_CANDIDATES]

    phrases = [
        x["phrase"]
        for x in candidates
    ]

    # -----------------------------------------------------
    # Document embedding
    # -----------------------------------------------------

    doc_embedding = model.encode(
        "passage: " + text,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    phrase_embeddings = model.encode(
        [
            "query: " + p
            for p in phrases
        ],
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

        phrase = candidate[
            "phrase"
        ]

        sentence = find_sentence_context(
            text,
            phrase,
            lang
        )

        left, right, _ = (
            get_context_parts(
                sentence,
                phrase
            )
        )

        context = context_features(
            phrase,
            sentence,
            left,
            right,
            lang
        )

        e5 = float(similarity)

        # -------------------------------------------------
        # Context-aware score
        # -------------------------------------------------
        #
        # E5 = semantic relevance
        # Context = phrase quality
        #
        # YAKE is used only as a weak importance signal.
        # -------------------------------------------------

        yake_quality = 1 / (
            1 + candidate["yake_score"]
        )

        base_score = (
            0.55 * e5
            + 0.35 * context[
                "context_score"
            ]
            + 0.10 * yake_quality
        )

        scored.append({
            "phrase": phrase,
            "e5": e5,
            "yake": candidate[
                "yake_score"
            ],
            "context": context,
            "base_score": base_score
        })

    # -----------------------------------------------------
    # First ranking
    # -----------------------------------------------------

    scored.sort(
        key=lambda x: x["base_score"],
        reverse=True
    )

    # -----------------------------------------------------
    # Greedy final selection
    # -----------------------------------------------------

    selected = []

    remaining = scored.copy()

    while (
        remaining
        and len(selected) < TOP_K
    ):

        best = None
        best_score = -999

        for item in remaining:

            penalty = (
                redundancy_penalty(
                    item["phrase"],
                    selected
                )
            )

            final_score = (
                item["base_score"]
                - penalty
            )

            if final_score > best_score:

                best_score = final_score
                best = item

        if best is None:
            break

        # Quality threshold.
        # Do NOT force weak candidates.
        if best_score < 0.70:
            break

        best["redundancy_penalty"] = (
            redundancy_penalty(
                best["phrase"],
                selected
            )
        )

        best["final_score"] = best_score

        selected.append(best)

        remaining.remove(best)

    stats[lang][
        "final"
    ] += len(selected)

    print("\n" + "=" * 70)
    print(
        f"{lang.upper()} | "
        f"ID: {record.get('ID')}"
    )
    print("=" * 70)

    print("\nFINAL KEY PHRASES:")

    for i, item in enumerate(
        selected,
        1
    ):

        c = item["context"]

        print(
            f"{i}. {item['phrase']}\n"
            f"   E5={item['e5']:.4f} | "
            f"Context={c['context_score']:.3f} | "
            f"Boundary={c['boundary']:.2f} | "
            f"Action={c['action']:.2f} | "
            f"Position={c['position']:.2f} | "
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

print(
    f"\nTOTAL candidates : "
    f"{total_candidates}"
)

print(
    f"TOTAL final      : "
    f"{total_final}"
)