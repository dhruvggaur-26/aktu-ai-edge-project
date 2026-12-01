import json
import yake
import re
import collections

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

data = [
    json.loads(line)
    for line in open(PATH, encoding="utf-8")
]

kept = {
    lang: collections.Counter()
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

    text = record.get("Text", "")
    text = re.sub(r"[।,!?;:]", " ", text)

    for keyword, score in extractors[lang].extract_keywords(text):
        word = keyword.lower().strip()

        if word not in STOPWORDS[lang]:
            kept[lang][word] += 1


for lang in ["en", "hi", "mr"]:
    print(f"\n{'=' * 60}")
    print(f"{lang.upper()} — TOP 50 KEPT CANDIDATES")
    print(f"{'=' * 60}")

    total_docs = sum(
        1 for r in data
        if r.get("Detected_Language") == lang
    )

    for i, (word, count) in enumerate(
        kept[lang].most_common(50),
        start=1
    ):
        pct = count / total_docs * 100
        print(f"{i:02d}. {word:<25} {count:>4} docs  ({pct:5.1f}%)")
