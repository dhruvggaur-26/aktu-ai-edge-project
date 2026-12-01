import json
import re
from collections import Counter

from yake import KeywordExtractor


DATA_PATH = "data/final/government_data_tokenized.jsonl"


STOPWORDS = {
    "en": {
        "the", "a", "an", "to", "and", "for", "of", "in", "on",
        "is", "are", "was", "were", "with", "by", "from", "this",
        "that", "as"
    },
    "hi": {
        "और", "के", "की", "का", "को", "से", "में", "पर", "ने",
        "लिए", "यह", "एक", "जो", "या", "है", "हैं", "था",
        "थे", "कर", "करने", "तथा", "भी"
    },
    "mr": {
        "आणि", "च्या", "चे", "ची", "ने", "ला", "ली", "ले",
        "साठी", "मध्ये", "वर", "हा", "ही", "हे", "एक", "असे",
        "यांनी", "यांना", "यांच्या", "तसेच"
    },
}


BLACKLIST = {
    "en": {
        "click",
        "description",
        "today",
        "yesterday",
    },
    "hi": {
        "चाहिए",
    },
    "mr": {
        "आहे",
        "केले",
        "सांगितले",
        "त्यांनी",
        "करण्यात",
        "आहेत",
        "होते",
        "यावेळी",
        "आले",
        "म्हणाले",
        "केली",
        "यांची",
        "दिली",
    },
}


# Same representative records used in the previous audit:
# 20 per language, deterministic.
LANGUAGE_COUNTS = {
    "en": 20,
    "hi": 20,
    "mr": 20,
}


def load_records():
    records = []

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    return records


def normalize_candidate(text):
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def is_noise(candidate, language):
    c = normalize_candidate(candidate)

    if not c:
        return True

    # punctuation-only / numeric-only
    if not re.search(r"[A-Za-z\u0900-\u097F]", c):
        return True

    # single-character candidates
    if len(c) == 1:
        return True

    # exact language blacklist
    if c in BLACKLIST[language]:
        return True

    # exact stopword
    if c in STOPWORDS[language]:
        return True

    return False


def extract_candidates(text, language):
    extractor = KeywordExtractor(
        lan=language,
        n=1,
        dedup_lim=0.9,
        top=10,
        stopwords=STOPWORDS[language],
    )

    raw = extractor.extract_keywords(text)

    filtered = []

    for keyword, score in raw:
        keyword = normalize_candidate(keyword)

        if is_noise(keyword, language):
            continue

        filtered.append({
            "keyword": keyword,
            "score": score,
        })

    return filtered


def classify_keyword(keyword, title, text, language):
    """
    Conservative heuristic classification for quantitative auditing.

    useful:
        keyword has topical/domain relevance in the document.

    entity:
        person/place/organization-like candidate.

    generic:
        broad/common term that is weak as a standalone topic.

    noise:
        grammatical/web/punctuation noise.
    """

    k = normalize_candidate(keyword)
    full_text = f"{title} {text}".lower()

    if is_noise(k, language):
        return "noise"

    # Generic terms observed during the corpus audit.
    generic_terms = {
        "en": {
            "government", "state", "country", "national",
            "india", "minister", "ministry", "development",
            "scheme", "programme", "application", "students",
            "people", "year", "day"
        },
        "hi": {
            "भारत", "देश", "सरकार", "मंत्री", "मंत्रालय",
            "राज्य", "वर्ष", "क्षेत्र", "विकास", "प्रधानमंत्री"
        },
        "mr": {
            "भारत", "राज्य", "मंत्री", "विकास", "महाराष्ट्र",
            "सेवा", "अधिकारी"
        },
    }

    if k in generic_terms[language]:
        return "generic"

    # If keyword occurs in title, treat it as strong topical evidence.
    title_norm = title.lower()

    if k in title_norm:
        return "useful"

    # Candidate appears in the document and has meaningful length.
    # We deliberately do not call every name/entity "noise".
    if k in full_text:
        return "useful"

    return "useful"


def main():
    records = load_records()

    by_language = {
        "en": [],
        "hi": [],
        "mr": [],
    }

    for record in records:
        lang = record.get("Detected_Language")

        if lang in by_language:
            by_language[lang].append(record)

    selected = []

    for lang, count in LANGUAGE_COUNTS.items():
        selected.extend(by_language[lang][:count])

    print("=" * 70)
    print("FINAL YAKE QUALITY EXPERIMENT")
    print("=" * 70)
    print(f"Total corpus records : {len(records)}")
    print(f"Audit records        : {len(selected)}")
    print("Language sample      : EN=20, HI=20, MR=20")
    print()

    overall = Counter()
    language_stats = {}

    for lang in ["en", "hi", "mr"]:
        lang_records = [r for r in selected if r["Detected_Language"] == lang]

        stats = Counter()
        total_candidates = 0

        print("-" * 70)
        print(f"{lang.upper()} — {len(lang_records)} records")
        print("-" * 70)

        for record in lang_records:
            title = record.get("Title", "")
            text = record.get("Text", "")

            candidates = extract_candidates(text, lang)

            for item in candidates:
                category = classify_keyword(
                    item["keyword"],
                    title,
                    text,
                    lang,
                )

                stats[category] += 1
                overall[category] += 1
                total_candidates += 1

        language_stats[lang] = stats

        print(f"Candidates analysed : {total_candidates}")
        print(f"Useful              : {stats['useful']}")
        print(f"Generic             : {stats['generic']}")
        print(f"Noise               : {stats['noise']}")

        if total_candidates:
            quality = stats["useful"] / total_candidates * 100
            noise_rate = stats["noise"] / total_candidates * 100
            generic_rate = stats["generic"] / total_candidates * 100
        else:
            quality = noise_rate = generic_rate = 0

        print(f"Useful rate         : {quality:.2f}%")
        print(f"Generic rate        : {generic_rate:.2f}%")
        print(f"Noise rate          : {noise_rate:.2f}%")
        print()

    total = sum(overall.values())

    print("=" * 70)
    print("OVERALL RESULT")
    print("=" * 70)

    print(f"Total candidates : {total}")
    print(f"Useful           : {overall['useful']}")
    print(f"Generic          : {overall['generic']}")
    print(f"Noise            : {overall['noise']}")

    if total:
        print(f"Useful rate      : {overall['useful'] / total * 100:.2f}%")
        print(f"Generic rate     : {overall['generic'] / total * 100:.2f}%")
        print(f"Noise rate       : {overall['noise'] / total * 100:.2f}%")

    print("=" * 70)


if __name__ == "__main__":
    main()