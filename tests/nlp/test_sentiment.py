
import pytest

from src.nlp.sentiment import (
    SUPPORTED_LANGUAGES,
    _normalize_label,
    analyze_sentiment,
)


@pytest.mark.parametrize("language", ["en", "hi", "mr"])
def test_supported_languages(language):
    assert language in SUPPORTED_LANGUAGES


@pytest.mark.parametrize(
    ("raw_label", "expected"),
    [
        ("positive", "positive"),
        ("Positive", "positive"),
        ("negative", "negative"),
        ("Negative", "negative"),
        ("neutral", "neutral"),
        ("Neutral", "neutral"),
    ],
)
def test_normalize_label(raw_label, expected):
    assert _normalize_label(raw_label) == expected


def test_unknown_label_raises_error():
    with pytest.raises(ValueError):
        _normalize_label("LABEL_0")


@pytest.mark.parametrize(
    ("text", "language", "error"),
    [
        ("", "en", ValueError),
        ("   ", "hi", ValueError),
        (None, "en", TypeError),
        ("Some text", "fr", ValueError),
        ("Some text", None, TypeError),
    ],
)
def test_invalid_input(text, language, error):
    with pytest.raises(error):
        analyze_sentiment(text, language)


@pytest.mark.parametrize(
    ("language", "text"),
    [
        ("en", "The government launched a helpful new scheme."),
        ("hi", "सरकार ने एक नई और उपयोगी योजना शुरू की।"),
        ("mr", "सरकारने एक नवीन आणि उपयुक्त योजना सुरू केली."),
    ],
)
def test_sentiment_output_schema(language, text):
    result = analyze_sentiment(text, language)

    assert result["language"] == language
    assert result["sentiment"] in {
        "positive", "negative", "neutral"
    }
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["model"]
