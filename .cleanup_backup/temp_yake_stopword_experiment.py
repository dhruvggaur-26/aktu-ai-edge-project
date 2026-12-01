import json
import yake
import re
import collections

PATH = "data/final/government_data_tokenized.jsonl"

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
        "साठी", "मध्ये", "वर", "हा", "ही", "हे", "एक",
        "असे", "यांनी", "यांना", "यांच्या", "तसेच"
    }
}

data = [
    json.loads(line)
    for line in open(PATH, encoding="utf-8")
]

stats = {
    lang: {
        "docs": 0,
        "raw": 0,
        "kept": 0,
        "removed": 0,
        "removed_words": collections.Counter(),
        "kept_words": collections.Counter(),
    }
    for lang in STOPWORDS
}

extractors = {
    lang: yake.KeywordExtractor(
        lan=lang,
        n=1,
        top=10
    )
    for lang in STOPWORDS
}

for record in data:
    lang = record.get("Detected_Language")

    if lang not in STOPWORDS:
        continue

    stats[lang]["docs"] += 1

    text = record.get("Text", "")
    text = re.sub(r"[।,!?;:]", " ", text)

    candidates = extractors[lang].extract_keywords(text)

    for keyword, score in candidates:
        word = keyword.lower().strip()

        stats[lang]["raw"] += 1

        if word in STOPWORDS[lang]:
            stats[lang]["removed"] += 1
            stats[lang]["removed_words"][word] += 1
        else:
            stats[lang]["kept"] += 1
            stats[lang]["kept_words"][word] += 1


for lang, s in stats.items():
    print(f"\n=== {lang} ===")
    print(f"Documents       : {s['docs']}")
    print(f"Raw candidates  : {s['raw']}")
    print(f"Kept candidates : {s['kept']}")
    print(f"Removed         : {s['removed']}")
    print(f"Removal rate    : {s['removed'] / s['raw'] * 100:.2f}%")

    print("\nTop removed:")
    for word, count in s["removed_words"].most_common(20):
        print(f"  {word:<20} {count}")

    print("\nTop kept:")
    for word, count in s["kept_words"].most_common(20):
        print(f"  {word:<20} {count}")
