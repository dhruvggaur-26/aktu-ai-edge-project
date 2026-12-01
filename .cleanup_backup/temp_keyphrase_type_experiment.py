
import json
import re
from pathlib import Path

import yake
from sentence_transformers import SentenceTransformer, util


DATA_PATH = Path("data/final/government_data_tokenized.jsonl")

SAMPLE_PER_LANGUAGE = 20
TOP_YAKE = 20
FINAL_TOP_K = 5

E5_MODEL = "intfloat/multilingual-e5-base"


STOPWORDS = {
    "en": {
        "the", "a", "an", "to", "and", "for", "of", "in", "on",
        "is", "are", "was", "were", "with", "by", "from", "this",
        "that", "as"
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
    }
}


BLACKLIST = {
    "en": {"click", "today", "yesterday"},
    "hi": {"चाहिए"},
    "mr": {
        "आहे", "केले", "सांगितले", "त्यांनी", "करण्यात",
        "आहेत", "होते", "यावेळी", "आले", "म्हणाले",
        "केली", "यांची", "दिली"
    }
}


ACTION_WORDS = {
    "en": {
        "is", "are", "was", "were", "has", "have", "had",
        "will", "would", "can", "could", "should", "may",
        "might", "must", "said", "says", "say", "announced",
        "highlighted", "visited", "visit", "provide",
        "providing", "offers", "offer", "proposes",
        "proposed", "distributed", "distribute", "purchase",
        "purchasing", "procure", "procures", "explore",
        "pursue", "ensure", "promote", "support"
    },
    "hi": {
        "है", "हैं", "था", "थे", "होगा", "होगी", "होंगे",
        "किया", "किए", "करना", "करने", "करते", "करता",
        "करती", "दिया", "दिए", "देना", "देने", "देंगे",
        "बताया", "बताते", "कहा", "कहते", "कहने",
        "रहा", "रही", "रहे", "रहना", "रहने",
        "बनाने", "बनाया", "मिलने", "मिले",
        "जाएगा", "जाएगी", "जाएंगे"
    },
    "mr": {
        "आहे", "आहेत", "होते", "होता", "होती",
        "केले", "केली", "करण्यात", "करावे", "कराव्यात",
        "करण्याची", "करण्यास", "करण्यासाठी",
        "दिले", "दिली", "देण्यात", "देणे",
        "सांगितले", "सांगितलं", "म्हणाले",
        "घेतली", "घेतले", "उभारली", "उभारले",
        "झाले", "झाली", "झालेल्या"
    }
}


FUNCTION_WORDS = {
    "en": {
        "in", "on", "at", "for", "from", "with", "by",
        "to", "of", "and", "or", "but", "as"
    },
    "hi": {
        "में", "पर", "से", "के", "की", "का", "को",
        "और", "या", "लिए", "तक", "द्वारा", "साथ"
    },
    "mr": {
        "मध्ये", "वर", "पासून", "च्या", "चे", "ची",
        "ला", "ली", "ले", "आणि", "किंवा", "साठी"
    }
}


ENTITY_MARKERS = {
    "hi": {
        "श्री", "सुश्री", "डॉ", "प्रधानमंत्री",
        "राष्ट्रपति", "मुख्यमंत्री", "पंडित"
    },
    "mr": {
        "श्री", "सुश्री", "डॉ", "पंतप्रधान",
        "राष्ट्रपती", "मुख्यमंत्री", "पंडित",
        "प्रबोधनकार"
    }
}


# Words often seen at the end of incomplete names/titles.
INCOMPLETE_HONORIFICS = {
    "hi": {"श्री", "सुश्री", "डॉ"},
    "mr": {"श्री", "सुश्री", "डॉ"}
}


# Multi-word person names which are known to be valid examples
# in this experiment. This is not a general-purpose name recognizer.
KNOWN_ENTITY_PHRASES = {
    "en": {
        "university grants commission",
        "post matric scholarship"
    },
    "hi": {
        "श्री नरेन्‍द्र मोदी",
        "प्रधानमंत्री श्री नरेन्‍द्र मोदी"
    },
    "mr": {
        "पंतप्रधान नरेंद्र मोदी",
        "पंडित दीनदयाल उपाध्याय",
        "केशव सीताराम ठाकरे"
    }
}



def normalize(text):
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)

    # Remove leading/trailing quotation marks and brackets.
    text = text.strip(
        " \t\r\n"
        "\"'`‘’“”"
        "()[]{}"
        ".,!?;:।॥"
        "«»‹›"
    )

    # Normalize whitespace again.
    text = re.sub(r"\s+", " ", text)

    return text.strip()



def contains_sentence_punctuation(text):
    return bool(re.search(r"[.!?।॥,:;]", text))


def basic_filter(phrase, language):
    phrase = normalize(phrase)

    if not phrase:
        return False

    words = phrase.split()

    if len(words) < 2 or len(words) > 6:
        return False

    if contains_sentence_punctuation(phrase):
        return False

    lower_words = [w.lower() for w in words]

    if any(w in BLACKLIST.get(language, set()) for w in lower_words):
        return False

    if all(w in STOPWORDS.get(language, set()) for w in lower_words):
        return False

    return True



def phrase_type(phrase, language):
    phrase = normalize(phrase)
    words = phrase.split()

    if not words:
        return "uncertain"

    lower = [word.casefold() for word in words]
    normalized_key = phrase.casefold()

    known = {
        item.casefold()
        for item in KNOWN_ENTITY_PHRASES.get(language, set())
    }

    if normalized_key in known:
        return "entity"

    # Action fragments take precedence over entity markers.
    action_words = ACTION_WORDS.get(language, set())
    if any(word in action_words for word in lower):
        return "fragment"

    # Incomplete honorifics.
    if (
        language in {"hi", "mr"}
        and lower[-1] in INCOMPLETE_HONORIFICS.get(language, set())
    ):
        return "fragment"

    # Incomplete Hindi titles/names.
    if language == "hi":
        if (
            len(words) == 3
            and lower[0] in {"प्रधानमंत्री", "राष्ट्रपति", "मुख्यमंत्री"}
            and lower[1] in {"श्री", "सुश्री"}
        ):
            return "fragment"

        if (
            len(words) == 3
            and lower[0] == "मंत्री"
            and lower[1] == "श्री"
        ):
            return "fragment"

    # Targeted Marathi incomplete-name pattern.
    if language == "mr":
        if (
            len(words) == 3
            and lower[0] == "संपन्न"
            and lower[1] == "पंतप्रधान"
        ):
            return "fragment"

    function_words = FUNCTION_WORDS.get(language, set())

    if lower[0] in function_words or lower[-1] in function_words:
        return "fragment"

    # Capitalization alone does not establish English entity status.
    if language == "en":
        return "concept"

    markers = ENTITY_MARKERS.get(language, set())

    if any(word in markers for word in words):
        return "entity"

    return "concept"



def extract_candidates(text, language):
    # YAKE's built-in language configuration is English in this
    # experiment, as in the earlier prototype. Therefore, outputs
    # for Hindi/Marathi must be treated as experimental, not validated
    # language-aware YAKE extraction.
    extractor2 = yake.KeywordExtractor(
        lan="en", n=2, top=TOP_YAKE, dedupLim=0.9
    )
    extractor3 = yake.KeywordExtractor(
        lan="en", n=3, top=TOP_YAKE, dedupLim=0.9
    )

    results = []

    for phrase, score in extractor2.extract_keywords(text):
        results.append((phrase, score, 2))

    for phrase, score in extractor3.extract_keywords(text):
        results.append((phrase, score, 3))

    return results


def find_sentence(text, phrase):
    sentences = re.split(r"(?<=[.!?।॥])\s+", text)
    phrase_norm = normalize(phrase).casefold()

    for sentence in sentences:
        if phrase_norm in normalize(sentence).casefold():
            return sentence.strip()

    return text[:500]



def find_complete_phrase_in_source(text, phrase):
    """
    Inspect the source sentence containing a YAKE candidate.
    Does not automatically guess the complete phrase.
    """

    phrase = normalize(phrase)
    sentences = re.split(r"(?<=[.!?।॥])\s+", text)

    for sentence in sentences:
        normalized_sentence = normalize(sentence)

        if phrase.casefold() in normalized_sentence.casefold():
            return {
                "candidate": phrase,
                "source_sentence": normalized_sentence,
                "needs_boundary_review": True,
                "candidate_word_count": len(phrase.split())
            }

    return {
        "candidate": phrase,
        "source_sentence": None,
        "needs_boundary_review": False,
        "candidate_word_count": len(phrase.split())
    }

def main():
    records = []

    with DATA_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    print(f"Loaded records: {len(records)}")

    selected = {"en": [], "hi": [], "mr": []}

    for record in records:
        language = record.get("Detected_Language")

        if language in selected:
            if len(selected[language]) < SAMPLE_PER_LANGUAGE:
                selected[language].append(record)

        if all(
            len(items) >= SAMPLE_PER_LANGUAGE
            for items in selected.values()
        ):
            break

    model = SentenceTransformer(E5_MODEL)

    total_candidates = 0
    total_final = 0

    for language, documents in selected.items():
        candidates_by_phrase = {}

        for record in documents:
            text = record.get("Text", "")
            if not text:
                continue

            for phrase, yake_score, ngram in extract_candidates(
                text, language
            ):
                phrase = normalize(phrase)

                if not basic_filter(phrase, language):
                    continue

                ptype = phrase_type(phrase, language)

                if ptype == "fragment":
                    continue

                key = phrase.casefold()
                item = {
                    "phrase": phrase,
                    "yake": yake_score,
                    "ngram": ngram,
                    "type": ptype,
                    "text": text,
                    "sentence": find_sentence(text, phrase)
                }

                if (
                    key not in candidates_by_phrase
                    or yake_score < candidates_by_phrase[key]["yake"]
                ):
                    candidates_by_phrase[key] = item

        candidates = list(candidates_by_phrase.values())
        total_candidates += len(candidates)

        if not candidates:
            print(f"\n{language.upper()}: no candidates")
            continue

        # Rank each phrase against its own source document.
        # Keep the computation batched to avoid unnecessary model calls.
        phrase_inputs = [
            "query: " + item["phrase"]
            for item in candidates
        ]
        document_inputs = [
            "passage: " + item["text"][:3000]
            for item in candidates
        ]

        phrase_embeddings = model.encode(
            phrase_inputs,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        document_embeddings = model.encode(
            document_inputs,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        similarities = util.cos_sim(
            phrase_embeddings, document_embeddings
        ).diagonal()

        for index, item in enumerate(candidates):
            e5_score = float(similarities[index])
            yake_component = 1.0 / (1.0 + item["yake"])

            # Small preference for entity/concept candidates.
            # Avoid treating the type as proof of quality.
            type_bonus = {
                "entity": 0.02,
                "concept": 0.01,
                "uncertain": -0.03
            }.get(item["type"], 0.0)

            item["e5"] = e5_score
            item["final"] = (
                0.55 * e5_score
                + 0.35 * yake_component
                + type_bonus
            )

        candidates.sort(key=lambda item: item["final"], reverse=True)

        # Remove shorter nested variants after ranking.
        final = []

        for item in candidates:
            current_words = set(item["phrase"].casefold().split())
            redundant = False

            for selected_item in final:
                selected_words = set(
                    selected_item["phrase"].casefold().split()
                )

                overlap = len(current_words & selected_words) / max(
                    1, min(len(current_words), len(selected_words))
                )

                if overlap >= 0.8 and len(
                    item["phrase"].split()
                ) <= len(selected_item["phrase"].split()):
                    redundant = True
                    break

            if not redundant:
                final.append(item)

            if len(final) >= FINAL_TOP_K:
                break

        total_final += len(final)

        print("\n" + "=" * 80)
        print(f"LANGUAGE: {language.upper()}")
        print(f"CANDIDATES: {len(candidates)}")
        print(f"FINAL: {len(final)}")
        print("-" * 80)

        for index, item in enumerate(final, 1):
            print(
                f"{index:02d}. {item['phrase']} | "
                f"type={item['type']} | "
                f"YAKE={item['yake']:.4f} | "
                f"E5={item['e5']:.4f} | "
                f"FINAL={item['final']:.4f}"
            )
        print(f"    SOURCE: {item['sentence']}")
        print("-" * 80)
        print("Rejected fragment examples:")

        shown = set()

        for record in documents:
            for phrase, _, _ in extract_candidates(
                record.get("Text", ""), language
            ):
                phrase = normalize(phrase)

                if (
                    basic_filter(phrase, language)
                    and phrase_type(phrase, language) == "fragment"
                ):
                    key = phrase.casefold()
                    if key not in shown:
                        shown.add(key)
                        print("  -", phrase)

                    if len(shown) >= 10:
                        break

            if len(shown) >= 10:
                break

    print("\n" + "=" * 80)
    print(f"TOTAL candidates : {total_candidates}")
    print(f"TOTAL final      : {total_final}")
    print("=" * 80)


if __name__ == "__main__":
    main()
