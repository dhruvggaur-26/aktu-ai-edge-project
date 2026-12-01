
"""Lightweight multilingual, evidence-based relationship extraction."""

import re
from typing import Any


RELATION_PATTERNS = {
    "en": [
        ("launched", r"\b(?:launched|introduced|announced)\b"),
        ("implemented_by", r"\bimplemented by\b"),
        ("administered_by", r"\badministered by\b"),
        ("provides_support_to", r"\b(?:supports?|provides support to|helps)\b"),
        ("related_to", r"\b(?:related to|associated with)\b"),
        ("funded_by", r"\bfunded by\b"),
        ("managed_by", r"\bmanaged by\b"),
    ],
    "hi": [
        ("launched", r"(?:शुरू किया|शुरू की|लॉन्च किया|लॉन्च की|शुरुआत की)"),
        ("implemented_by", r"(?:द्वारा लागू|के माध्यम से लागू)"),
        ("administered_by", r"(?:द्वारा संचालित|के अधीन संचालित)"),
        ("provides_support_to", r"(?:सहायता प्रदान|समर्थन प्रदान|मदद करता)"),
        ("related_to", r"(?:से संबंधित|से जुड़ा|से जुड़ी)"),
        ("funded_by", r"(?:द्वारा वित्तपोषित|से वित्त पोषित)"),
    ],
    "mr": [
        ("launched", r"(?:सुरू केली|सुरू केले|सुरुवात केली|लाँच केली)"),
        ("implemented_by", r"(?:मार्फत राबविण्यात|द्वारे लागू)"),
        ("administered_by", r"(?:द्वारे संचालित|च्या अंतर्गत चालवली)"),
        ("provides_support_to", r"(?:मदत करते|सहाय्य प्रदान|आर्थिक मदत)"),
        ("related_to", r"(?:संबंधित|शी संबंधित|शी निगडित)"),
        ("funded_by", r"(?:द्वारे अर्थसहाय्य|निधी दिला)"),
    ],
}


def _entity_texts(entities: Any) -> list[str]:
    """Read entity names from common NER output formats."""
    if isinstance(entities, dict):
        items = entities.get("entities", [])
    elif isinstance(entities, list):
        items = entities
    else:
        return []

    names = []
    for item in items:
        if isinstance(item, str):
            name = item
        elif isinstance(item, dict):
            name = (
                item.get("text")
                or item.get("entity")
                or item.get("word")
                or item.get("entity_text")
            )
        else:
            continue

        if isinstance(name, str) and name.strip():
            name = name.strip()
            if name not in names:
                names.append(name)

    return names


def extract_relationships(
    text: str, entities: Any, language: str
) -> dict:
    """Extract explicit relationships supported by a text sentence.

    Only returns a relationship when two extracted entity names occur
    on opposite sides of a recognized relation phrase in the same sentence.
    This is a lightweight pattern-based baseline, not a general relation model.
    """
    if not isinstance(text, str) or not text.strip():
        return {"relationships": []}

    language = language.strip().lower() if isinstance(language, str) else ""
    patterns = RELATION_PATTERNS.get(language, [])
    if not patterns:
        return {"relationships": []}

    entity_names = _entity_texts(entities)
    if len(entity_names) < 2:
        return {"relationships": []}

    relationships = []
    seen = set()

    # Sentence boundaries are intentionally conservative.
    sentences = re.split(r"(?<=[.!?।॥])\s+|\n+", text.strip())

    for sentence in sentences:
        for relation, pattern in patterns:
            for match in re.finditer(pattern, sentence, flags=re.IGNORECASE):
                left_text = sentence[:match.start()]
                right_text = sentence[match.end():]

                left_entities = [
                    name for name in entity_names
                    if re.search(re.escape(name), left_text, re.IGNORECASE)
                ]
                right_entities = [
                    name for name in entity_names
                    if re.search(re.escape(name), right_text, re.IGNORECASE)
                ]

                if left_entities and right_entities:
                    # Use the nearest entity on each side of the relation phrase (SVO).
                    subject = max(
                        left_entities,
                        key=lambda name: left_text.lower().rfind(name.lower()),
                    )
                    object_ = min(
                        right_entities,
                        key=lambda name: right_text.lower().find(name.lower()),
                    )
                elif len(left_entities) >= 2:
                    # In SOV languages like Hindi and Marathi, subject and object
                    # typically both appear before the verb pattern.
                    sorted_left = sorted(
                        left_entities,
                        key=lambda name: left_text.lower().find(name.lower()),
                    )
                    subject = sorted_left[0]
                    object_ = sorted_left[-1]
                else:
                    continue

                if subject.lower() == object_.lower():
                    continue

                item = {
                    "subject": subject,
                    "relation": relation,
                    "object": object_,
                    "evidence": sentence.strip(),
                    "language": language,
                }
                key = (
                    item["subject"].lower(),
                    item["relation"],
                    item["object"].lower(),
                    item["evidence"],
                )
                if key not in seen:
                    seen.add(key)
                    relationships.append(item)

    return {"relationships": relationships}
