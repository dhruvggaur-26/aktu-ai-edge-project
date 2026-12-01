
"""Multilingual sentiment analysis for SentiEdge AI."""

from functools import lru_cache
from typing import Any, Dict

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


SUPPORTED_LANGUAGES = {"en", "hi", "mr"}

# English and Hindi are supported by the Cardiff NLP model.
# Marathi uses a Marathi-specific model.
MODEL_BY_LANGUAGE = {
    "en": "cardiffnlp/twitter-xlm-roberta-base-sentiment",
    "hi": "cardiffnlp/twitter-xlm-roberta-base-sentiment",
    "mr": "l3cube-pune/marathi-sentiment-md",
}

MAX_LENGTH = 256


@lru_cache(maxsize=3)
def _load_model(model_id: str):
    """Load and cache a model only when first needed."""

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.eval()

    return tokenizer, model


def _normalize_label(label: str) -> str:
    """Normalize supported sentiment labels."""

    label = label.strip().lower()

    aliases = {
        "positive": "positive",
        "pos": "positive",
        "negative": "negative",
        "neg": "negative",
        "neutral": "neutral",
        "neu": "neutral",
    }

    if label not in aliases:
        raise ValueError(
            f"Unrecognized model sentiment label: {label!r}. "
            "Verify this model's label mapping before using it."
        )

    return aliases[label]


def analyze_sentiment(text: str, language: str) -> Dict[str, Any]:
    """
    Classify text sentiment.

    Returns:
        {
            "language": "en",
            "sentiment": "positive",
            "confidence": 0.91,
            "model": "model-id"
        }

    Confidence is the model's softmax score, not calibrated accuracy.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if not text.strip():
        raise ValueError("text must not be empty")

    if not isinstance(language, str):
        raise TypeError("language must be a string")

    language = language.strip().lower()

    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported language: {language}. "
            f"Supported languages: {sorted(SUPPORTED_LANGUAGES)}"
        )

    model_id = MODEL_BY_LANGUAGE[language]
    tokenizer, model = _load_model(model_id)

    inputs = tokenizer(
        text.strip(),
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
    )

    with torch.inference_mode():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=-1)[0]

    predicted_id = int(torch.argmax(probabilities).item())
    raw_label = model.config.id2label[predicted_id]
    sentiment = _normalize_label(raw_label)
    confidence = float(probabilities[predicted_id].item())

    return {
        "language": language,
        "sentiment": sentiment,
        "confidence": round(confidence, 4),
        "model": model_id,
    }
