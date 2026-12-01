
from src.nlp.semantic import extract_relationships


def test_extracts_explicit_english_relationship():
    text = "The Government launched PM-KISAN."
    entities = {
        "entities": [
            {"text": "Government"},
            {"text": "PM-KISAN"},
        ]
    }

    result = extract_relationships(text, entities, "en")

    assert len(result["relationships"]) == 1
    rel = result["relationships"][0]
    assert rel["subject"] == "Government"
    assert rel["relation"] == "launched"
    assert rel["object"] == "PM-KISAN"
    assert rel["evidence"] == text


def test_does_not_invent_relationship_without_pattern():
    text = "Government and PM-KISAN are mentioned here."
    entities = {
        "entities": [
            {"text": "Government"},
            {"text": "PM-KISAN"},
        ]
    }

    result = extract_relationships(text, entities, "en")

    assert result["relationships"] == []


def test_returns_empty_when_entities_missing():
    result = extract_relationships(
        "The Government launched PM-KISAN.",
        {"entities": []},
        "en",
    )

    assert result["relationships"] == []


def test_rejects_unsupported_language_safely():
    result = extract_relationships(
        "The Government launched PM-KISAN.",
        {
            "entities": [
                {"text": "Government"},
                {"text": "PM-KISAN"},
            ]
        },
        "fr",
    )

    assert result["relationships"] == []
def test_extracts_explicit_hindi_relationship():
    text = "सरकार ने नई योजना शुरू की।"
    entities = {
        "entities": [
            {"text": "सरकार"},
            {"text": "योजना"},
        ]
    }

    result = extract_relationships(text, entities, "hi")

    assert len(result["relationships"]) == 1
    rel = result["relationships"][0]
    assert rel["subject"] == "सरकार"
    assert rel["relation"] == "launched"
    assert rel["object"] == "योजना"
    assert rel["evidence"] == text


def test_extracts_explicit_marathi_relationship():
    text = "शासनाने नवीन योजना सुरू केली."
    entities = {
        "entities": [
            {"text": "शासनाने"},
            {"text": "योजना"},
        ]
    }

    result = extract_relationships(text, entities, "mr")

    assert len(result["relationships"]) == 1
    rel = result["relationships"][0]
    assert rel["subject"] == "शासनाने"
    assert rel["relation"] == "launched"
    assert rel["object"] == "योजना"
    assert rel["evidence"] == text