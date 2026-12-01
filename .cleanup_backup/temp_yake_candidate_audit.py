import json
from collections import defaultdict
from yake import KeywordExtractor

DATASET = "data/final/government_data_tokenized.jsonl"

BLACKLIST = {
    "en": {
        "click",
        "description",
        "today",
        "yesterday",
        "newly",
    },
    "hi": {
        "उन्होंने",
        "दोनों",
        "करेंगे",
        "चाहिए",
        "हमारे",
        "मैं",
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

STOPWORDS = {
    "en": {
        "the", "a", "an", "to", "and", "for", "of",
        "in", "on", "is", "are", "was", "were",
        "with", "by", "from", "this", "that", "as"
    },
    "hi": {
        "और", "के", "की", "का", "को", "से", "में",
        "पर", "ने", "लिए", "यह", "एक", "जो", "या",
        "है", "हैं", "था", "थे", "कर", "करने", "तथा", "भी"
    },
    "mr": {
        "आणि", "च्या", "चे", "ची", "ने", "ला", "ली",
        "ले", "साठी", "मध्ये", "वर", "हा", "ही", "हे",
        "एक", "असे", "यांनी", "यांना", "यांच्या", "तसेच"
    },
}


def normalize(candidate):
    return candidate.strip().lower()


records = []

with open(DATASET, encoding="utf-8") as f:
    for line in f:
        records.append(json.loads(line))


# Collect examples for each blacklist candidate
hits = defaultdict(list)

for record in records:
    lang = record.get("Detected_Language")
    text = record.get("Text", "")

    if lang not in BLACKLIST:
        continue

    extractor = KeywordExtractor(
        lan=lang,
        n=1,
        top=10,
        stopwords=STOPWORDS[lang],
    )

    keywords = extractor.extract_keywords(text)

    for candidate, score in keywords:
        normalized = normalize(candidate)

        if normalized in BLACKLIST[lang]:
            hits[(lang, normalized)].append({
                "id": record.get("ID"),
                "title": record.get("Title", ""),
                "text": text,
                "score": score,
            })


for lang in ["en", "hi", "mr"]:
    print("\n" + "=" * 75)
    print(lang.upper())
    print("=" * 75)

    for term in sorted(BLACKLIST[lang]):
        examples = hits[(lang, term)]

        print(f"\n[{term}] YAKE candidate hits: {len(examples)}")

        for i, item in enumerate(examples[:10], 1):
            print(f"\n  Example {i}")
            print(f"  ID    : {item['id']}")
            print(f"  Title : {item['title']}")
            print(f"  Score : {item['score']:.6f}")
            print(f"  Text  : {item['text'][:350]}")