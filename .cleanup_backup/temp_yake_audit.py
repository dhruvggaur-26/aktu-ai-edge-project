import json
import yake
import re
import random

PATH = "data/final/government_data_tokenized.jsonl"
OUT = "temp_yake_audit.txt"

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

random.seed(42)

groups = {}

for lang in ["en", "hi", "mr"]:
    records = [
        r for r in data
        if r.get("Detected_Language") == lang
    ]

    groups[lang] = random.sample(records, 20)

extractors = {
    lang: yake.KeywordExtractor(
        lan=lang,
        n=1,
        top=10
    )
    for lang in STOPWORDS
}

with open(OUT, "w", encoding="utf-8") as f:

    for lang in ["en", "hi", "mr"]:

        f.write("\n" + "=" * 70 + "\n")
        f.write(f"{lang.upper()} — 20 RECORD AUDIT\n")
        f.write("=" * 70 + "\n")

        for i, record in enumerate(groups[lang], start=1):

            text = re.sub(
                r"[।,!?;:]",
                " ",
                record.get("Text", "")
            )

            candidates = []

            for keyword, score in extractors[lang].extract_keywords(text):
                word = keyword.lower().strip()

                if word not in STOPWORDS[lang]:
                    candidates.append((word, score))

            f.write(f"\n[{i:02d}] ID: {record.get('ID')}\n")
            f.write(f"Title: {record.get('Title', '')}\n")
            f.write("Candidates:\n")

            for word, score in candidates:
                f.write(f"  - {word} | {score:.4f}\n")

print(f"Audit saved to: {OUT}")
