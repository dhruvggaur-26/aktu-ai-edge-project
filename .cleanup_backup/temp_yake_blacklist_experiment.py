import json
import yake
import re

PATH = "data/final/government_data_tokenized.jsonl"

STOPWORDS = {
    "en": {
        "the","a","an","to","and","for","of","in","on","is","are",
        "was","were","with","by","from","this","that","as"
    },
    "hi": {
        "और","के","की","का","को","से","में","पर","ने","लिए","यह",
        "एक","जो","या","है","हैं","था","थे","कर","करने","तथा","भी"
    },
    "mr": {
        "आणि","च्या","चे","ची","ने","ला","ली","ले","साठी","मध्ये",
        "वर","हा","ही","हे","एक","असे","यांनी","यांना","यांच्या","तसेच"
    }
}

BLACKLIST = {
    "en": {
        "click", "today", "yesterday", "description", "newly"
    },
    "hi": {
        "उन्होंने", "करेंगे", "चाहिए", "मैं", "हमारे", "दोनों"
    },
    "mr": {
        "आहे", "केले", "सांगितले", "आहेत", "होते", "आले",
        "म्हणाले", "केली", "दिली", "यावेळी", "करण्यात",
        "त्यांनी", "यांची"
    }
}

data = [
    json.loads(line)
    for line in open(PATH, encoding="utf-8")
]

extractors = {
    lang: yake.KeywordExtractor(
        lan=lang,
        n=1,
        top=10
    )
    for lang in STOPWORDS
}

stats = {
    lang: {
        "raw": 0,
        "stopword_removed": 0,
        "blacklist_removed": 0,
        "kept": 0,
        "blacklist_hits": {}
    }
    for lang in STOPWORDS
}

for record in data:
    lang = record.get("Detected_Language")

    if lang not in STOPWORDS:
        continue

    text = re.sub(
        r"[।,!?;:]",
        " ",
        record.get("Text", "")
    )

    for keyword, score in extractors[lang].extract_keywords(text):

        word = keyword.lower().strip()
        stats[lang]["raw"] += 1

        if word in STOPWORDS[lang]:
            stats[lang]["stopword_removed"] += 1
            continue

        if word in BLACKLIST[lang]:
            stats[lang]["blacklist_removed"] += 1
            stats[lang]["blacklist_hits"][word] = (
                stats[lang]["blacklist_hits"].get(word, 0) + 1
            )
            continue

        stats[lang]["kept"] += 1


for lang, s in stats.items():

    print("\n" + "=" * 60)
    print(lang.upper())

    print(f"Raw candidates       : {s['raw']}")
    print(f"Stopwords removed    : {s['stopword_removed']}")
    print(f"Blacklist removed    : {s['blacklist_removed']}")
    print(f"Final kept            : {s['kept']}")

    total_removed = (
        s["stopword_removed"] +
        s["blacklist_removed"]
    )

    print(
        f"Total removal rate   : "
        f"{total_removed / s['raw'] * 100:.2f}%"
    )

    print("\nBlacklist hits:")
    for word, count in sorted(
        s["blacklist_hits"].items(),
        key=lambda x: x[1],
        reverse=True
    ):
        print(f"  {word:<20} {count}")
