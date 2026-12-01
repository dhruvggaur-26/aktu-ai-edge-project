"""
Rich Concept Representation Evaluation
=======================================

Compares three concept representations for Concept Discovery:

A. Description only
B. Description + Include guidance
C. Description + Include guidance + Exclude penalty

The same:
- 60 manually annotated records
- 20-concept taxonomy
- 3 multilingual embedding models
- deterministic document chunking

are used for all experiments.

Original datasets and baseline evaluation files are never modified.
"""

import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


# ============================================================
# Paths
# ============================================================

DATA_FILE = Path(
    "data/final/concept_evaluation_annotated.jsonl"
)

TAXONOMY_FILE = Path(
    "tests/nlp/concept_taxonomy.py"
)

OUTPUT_DIR = Path(
    "data/final/concept_rich_evaluation"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Candidate models
# ============================================================

MODELS = {
    "IndicSBERT": (
        "l3cube-pune/indic-sentence-similarity-sbert"
    ),
    "Multilingual-MPNet": (
        "sentence-transformers/"
        "paraphrase-multilingual-mpnet-base-v2"
    ),
    "Multilingual-E5": (
        "intfloat/multilingual-e5-base"
    ),
}


# ============================================================
# Evaluation settings
# ============================================================

TOP_K_VALUES = [1, 2, 3, 5]

CHUNK_SIZE = 1800
CHUNK_OVERLAP = 200

# Exclude similarity penalty weight.
# This is intentionally fixed for this experiment.
EXCLUDE_PENALTY = 0.20


# ============================================================
# Load JSONL
# ============================================================

def load_jsonl(path):

    records = []

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            try:
                records.append(
                    json.loads(line)
                )

            except json.JSONDecodeError as exc:

                raise ValueError(
                    f"Invalid JSON at line "
                    f"{line_number}: {exc}"
                ) from exc

    return records


# ============================================================
# Load taxonomy
# ============================================================

def load_taxonomy():

    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "concept_taxonomy",
        TAXONOMY_FILE
    )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(module)

    module.validate_taxonomy()

    return module.CONCEPT_TAXONOMY


# ============================================================
# Text cleaning
# ============================================================

def clean_text(text):

    if not isinstance(text, str):
        return ""

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ============================================================
# Deterministic chunking
# ============================================================

def chunk_text(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):

    text = clean_text(text)

    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    chunks = []

    start = 0
    text_length = len(text)

    while start < text_length:

        end = min(
            start + chunk_size,
            text_length
        )

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        start = end - overlap

    return chunks


# ============================================================
# E5 formatting
# ============================================================

def format_document_chunks(
    text,
    model_label
):

    chunks = chunk_text(text)

    if model_label == "Multilingual-E5":

        return [
            f"query: {chunk}"
            for chunk in chunks
        ]

    return chunks


# ============================================================
# Concept representation builders
# ============================================================

def build_description_only(
    concept_name,
    concept_info
):

    return (
        f"{concept_name}. "
        f"{concept_info['description']}"
    )


def build_description_include(
    concept_name,
    concept_info
):

    include_text = ", ".join(
        concept_info["include"]
    )

    return (
        f"{concept_name}. "
        f"{concept_info['description']} "
        f"Relevant examples include: "
        f"{include_text}."
    )


def build_positive_representation(
    concept_name,
    concept_info
):

    return build_description_include(
        concept_name,
        concept_info
    )


def build_negative_representation(
    concept_name,
    concept_info
):

    exclude_text = ", ".join(
        concept_info["exclude"]
    )

    return (
        f"Examples that should NOT be classified "
        f"as {concept_name}: "
        f"{exclude_text}."
    )


# ============================================================
# Model-specific concept formatting
# ============================================================

def format_for_model(
    text,
    model_label
):

    if model_label == "Multilingual-E5":

        return f"passage: {text}"

    return text


# ============================================================
# Encode document
# ============================================================

def encode_document(
    model,
    text,
    model_label
):

    chunks = format_document_chunks(
        text,
        model_label
    )

    if not chunks:

        raise ValueError(
            "Document contains no usable text."
        )

    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    document_embedding = np.mean(
        embeddings,
        axis=0
    )

    norm = np.linalg.norm(
        document_embedding
    )

    if norm == 0:

        raise ValueError(
            "Zero document embedding."
        )

    document_embedding = (
        document_embedding / norm
    )

    return document_embedding


# ============================================================
# Encode concept representations
# ============================================================

def encode_concept_representations(
    model,
    taxonomy,
    model_label,
    representation
):

    concept_ids = list(
        taxonomy.keys()
    )

    positive_texts = []
    negative_texts = []

    for concept_id in concept_ids:

        concept_info = taxonomy[
            concept_id
        ]

        concept_name = concept_info[
            "name"
        ]

        if representation == "description":

            positive_text = (
                build_description_only(
                    concept_name,
                    concept_info
                )
            )

        elif representation == "description_include":

            positive_text = (
                build_description_include(
                    concept_name,
                    concept_info
                )
            )

        elif representation == "description_include_exclude":

            positive_text = (
                build_positive_representation(
                    concept_name,
                    concept_info
                )
            )

            negative_text = (
                build_negative_representation(
                    concept_name,
                    concept_info
                )
            )

            negative_texts.append(
                format_for_model(
                    negative_text,
                    model_label
                )
            )

        else:

            raise ValueError(
                f"Unknown representation: "
                f"{representation}"
            )

        positive_texts.append(
            format_for_model(
                positive_text,
                model_label
            )
        )

    positive_embeddings = model.encode(
        positive_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    if representation == "description_include_exclude":

        negative_embeddings = model.encode(
            negative_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    else:

        negative_embeddings = None

    return (
        concept_ids,
        positive_embeddings,
        negative_embeddings
    )


# ============================================================
# Rank concepts
# ============================================================

def rank_concepts(
    document_embedding,
    concept_ids,
    positive_embeddings,
    negative_embeddings=None
):

    positive_scores = (
        positive_embeddings
        @ document_embedding
    )

    if negative_embeddings is not None:

        negative_scores = (
            negative_embeddings
            @ document_embedding
        )

        final_scores = (
            positive_scores
            - EXCLUDE_PENALTY
            * negative_scores
        )

    else:

        negative_scores = np.zeros(
            len(concept_ids)
        )

        final_scores = positive_scores

    ranked_indices = np.argsort(
        -final_scores
    )

    ranked = []

    for index in ranked_indices:

        ranked.append({
            "concept_id": concept_ids[index],
            "score": float(
                final_scores[index]
            ),
            "positive_score": float(
                positive_scores[index]
            ),
            "negative_score": float(
                negative_scores[index]
            ),
        })

    return ranked


# ============================================================
# Expected concept IDs
# ============================================================

def get_expected_ids(
    expected_names,
    taxonomy
):

    name_to_id = {
        info["name"]: concept_id
        for concept_id, info
        in taxonomy.items()
    }

    expected_ids = set()

    for name in expected_names:

        if name not in name_to_id:

            raise ValueError(
                f"Unknown concept: {name}"
            )

        expected_ids.add(
            name_to_id[name]
        )

    return expected_ids


# ============================================================
# Metrics
# ============================================================

def calculate_metrics(
    ranked_concepts,
    expected_names,
    taxonomy,
    k
):

    expected_ids = get_expected_ids(
        expected_names,
        taxonomy
    )

    predicted_ids = {
        item["concept_id"]
        for item in ranked_concepts[:k]
    }

    true_positives = len(
        expected_ids & predicted_ids
    )

    precision = (
        true_positives / k
        if k > 0
        else 0.0
    )

    recall = (
        true_positives / len(expected_ids)
        if expected_ids
        else 0.0
    )

    if precision + recall == 0:

        f1 = 0.0

    else:

        f1 = (
            2 * precision * recall
            / (precision + recall)
        )

    hit = (
        1.0
        if true_positives > 0
        else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "hit": hit,
    }


# ============================================================
# Reciprocal Rank
# ============================================================

def reciprocal_rank(
    ranked_concepts,
    expected_names,
    taxonomy
):

    expected_ids = get_expected_ids(
        expected_names,
        taxonomy
    )

    for rank, item in enumerate(
        ranked_concepts,
        start=1
    ):

        if item["concept_id"] in expected_ids:

            return 1.0 / rank

    return 0.0


# ============================================================
# Aggregate metrics
# ============================================================

def aggregate_metrics(
    model_results,
    language_counts
):

    summary = {}

    for k in TOP_K_VALUES:

        key = f"@{k}"

        summary[key] = {}

        for metric in [
            "precision",
            "recall",
            "f1",
            "hit",
        ]:

            values = [
                result["metrics"][key][metric]
                for result in model_results
            ]

            summary[key][metric] = float(
                np.mean(values)
            )

    summary["MRR"] = float(
        np.mean([
            result["reciprocal_rank"]
            for result in model_results
        ])
    )

    # Language-wise Recall@3
    language_recall_at_3 = {}

    for language in sorted(
        language_counts.keys()
    ):

        values = [
            result["metrics"]["@3"]["recall"]
            for result in model_results
            if result["language"] == language
        ]

        language_recall_at_3[language] = (
            float(np.mean(values))
            if values
            else 0.0
        )

    summary[
        "language_recall_at_3"
    ] = language_recall_at_3

    return summary


# ============================================================
# Error statistics
# ============================================================

def calculate_error_statistics(
    model_results,
    taxonomy
):

    name_to_id = {
        info["name"]: concept_id
        for concept_id, info
        in taxonomy.items()
    }

    concept_stats = {}

    for concept_id, concept_info in (
        taxonomy.items()
    ):

        concept_stats[
            concept_id
        ] = {
            "concept": concept_info["name"],
            "expected_count": 0,
            "correct_at_3": 0,
            "missed_at_3": 0,
            "false_positive_at_3": 0,
        }

    for result in model_results:

        expected_ids = {
            name_to_id[name]
            for name in result[
                "expected_concepts"
            ]
        }

        predicted_ids = {
            item["concept_id"]
            for item in result[
                "ranked_concepts"
            ][:3]
        }

        for concept_id in expected_ids:

            concept_stats[
                concept_id
            ]["expected_count"] += 1

            if concept_id in predicted_ids:

                concept_stats[
                    concept_id
                ]["correct_at_3"] += 1

            else:

                concept_stats[
                    concept_id
                ]["missed_at_3"] += 1

        for concept_id in predicted_ids:

            if concept_id not in expected_ids:

                concept_stats[
                    concept_id
                ]["false_positive_at_3"] += 1

    return concept_stats


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 75)
    print("Rich Concept Representation Evaluation")
    print("=" * 75)

    records = load_jsonl(
        DATA_FILE
    )

    taxonomy = load_taxonomy()

    print(
        f"\nEvaluation records : {len(records)}"
    )

    print(
        f"Concept taxonomy   : {len(taxonomy)}"
    )

    if len(records) != 60:

        raise ValueError(
            "Expected exactly 60 evaluation records."
        )

    language_counts = {}

    for record in records:

        language = record.get(
            "Language"
        )

        language_counts[language] = (
            language_counts.get(language, 0)
            + 1
        )

        if not record.get(
            "Expected_Concepts"
        ):

            raise ValueError(
                f"Missing Expected_Concepts "
                f"for ID {record.get('ID')}"
            )

    print("\nLanguage distribution:")

    for language, count in sorted(
        language_counts.items()
    ):

        print(
            f"  {language}: {count}"
        )

    representations = {
        "Description": "description",
        "Description+Include": (
            "description_include"
        ),
        "Description+Include+Exclude": (
            "description_include_exclude"
        ),
    }

    final_results = {}

    for representation_label, representation in (
        representations.items()
    ):

        print("\n" + "=" * 75)
        print(
            f"REPRESENTATION: "
            f"{representation_label}"
        )
        print("=" * 75)

        representation_results = {}

        for model_label, model_name in MODELS.items():

            print("\n" + "-" * 75)
            print(
                f"Model: {model_label}"
            )
            print(
                f"Name : {model_name}"
            )
            print("-" * 75)

            print("\nLoading model...")

            model = SentenceTransformer(
                model_name,
                device="cpu"
            )

            print("Model loaded.")

            print(
                "\nEncoding concept representations..."
            )

            (
                concept_ids,
                positive_embeddings,
                negative_embeddings
            ) = encode_concept_representations(
                model,
                taxonomy,
                model_label,
                representation
            )

            print(
                f"Encoded concepts: "
                f"{len(concept_ids)}"
            )

            model_results = []

            for index, record in enumerate(
                records,
                start=1
            ):

                record_id = record["ID"]

                language = record[
                    "Language"
                ]

                text = record["Text"]

                expected = record[
                    "Expected_Concepts"
                ]

                document_embedding = (
                    encode_document(
                        model,
                        text,
                        model_label
                    )
                )

                ranked = rank_concepts(
                    document_embedding,
                    concept_ids,
                    positive_embeddings,
                    negative_embeddings
                )

                metrics = {}

                for k in TOP_K_VALUES:

                    metrics[f"@{k}"] = (
                        calculate_metrics(
                            ranked,
                            expected,
                            taxonomy,
                            k
                        )
                    )

                rr = reciprocal_rank(
                    ranked,
                    expected,
                    taxonomy
                )

                top_predictions = []

                for item in ranked[:5]:

                    concept_id = item[
                        "concept_id"
                    ]

                    top_predictions.append({
                        "concept": taxonomy[
                            concept_id
                        ]["name"],
                        "score": item["score"],
                        "positive_score": (
                            item["positive_score"]
                        ),
                        "negative_score": (
                            item["negative_score"]
                        ),
                    })

                model_results.append({
                    "ID": record_id,
                    "language": language,
                    "expected_concepts": expected,
                    "metrics": metrics,
                    "reciprocal_rank": rr,
                    "ranked_concepts": ranked,
                    "top_predictions": top_predictions,
                })

                if index % 10 == 0:

                    print(
                        f"Processed: "
                        f"{index}/{len(records)}"
                    )

            summary = aggregate_metrics(
                model_results,
                language_counts
            )

            error_statistics = (
                calculate_error_statistics(
                    model_results,
                    taxonomy
                )
            )

            representation_results[
                model_label
            ] = {
                "model": model_name,
                "representation": representation_label,
                "exclude_penalty": (
                    EXCLUDE_PENALTY
                    if representation
                    == "description_include_exclude"
                    else 0.0
                ),
                "summary": summary,
                "concept_error_statistics": (
                    error_statistics
                ),
                "records": model_results,
            }

            print("\nSummary:")

            for k in TOP_K_VALUES:

                print(
                    f"\nTop {k}"
                )

                print(
                    f"  Precision: "
                    f"{summary[f'@{k}']['precision']:.4f}"
                )

                print(
                    f"  Recall   : "
                    f"{summary[f'@{k}']['recall']:.4f}"
                )

                print(
                    f"  F1       : "
                    f"{summary[f'@{k}']['f1']:.4f}"
                )

                print(
                    f"  Hit Rate : "
                    f"{summary[f'@{k}']['hit']:.4f}"
                )

            print(
                f"\nMRR: "
                f"{summary['MRR']:.4f}"
            )

            print(
                "\nRecall@3 by language:"
            )

            for language, value in (
                summary[
                    "language_recall_at_3"
                ].items()
            ):

                print(
                    f"  {language}: "
                    f"{value:.4f}"
                )

            # Save individual result
            safe_name = (
                representation.lower()
                .replace("+", "_")
            )

            output_file = (
                OUTPUT_DIR
                / f"{safe_name}_"
                f"{model_label.lower().replace('-', '_')}.json"
            )

            with output_file.open(
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    representation_results[
                        model_label
                    ],
                    file,
                    ensure_ascii=False,
                    indent=2,
                )

            print(
                f"\nSaved: {output_file}"
            )

            del model

        final_results[
            representation_label
        ] = representation_results

    # ========================================================
    # Comparison summary
    # ========================================================

    comparison = {}

    for representation_label, model_results in (
        final_results.items()
    ):

        comparison[
            representation_label
        ] = {}

        for model_label, result in (
            model_results.items()
        ):

            summary = result[
                "summary"
            ]

            comparison[
                representation_label
            ][model_label] = {
                "P@1": summary[
                    "@1"
                ]["precision"],

                "R@1": summary[
                    "@1"
                ]["recall"],

                "F1@1": summary[
                    "@1"
                ]["f1"],

                "P@2": summary[
                    "@2"
                ]["precision"],

                "R@2": summary[
                    "@2"
                ]["recall"],

                "F1@2": summary[
                    "@2"
                ]["f1"],

                "P@3": summary[
                    "@3"
                ]["precision"],

                "R@3": summary[
                    "@3"
                ]["recall"],

                "F1@3": summary[
                    "@3"
                ]["f1"],

                "P@5": summary[
                    "@5"
                ]["precision"],

                "R@5": summary[
                    "@5"
                ]["recall"],

                "F1@5": summary[
                    "@5"
                ]["f1"],

                "MRR": summary[
                    "MRR"
                ],

                "language_recall_at_3": (
                    summary[
                        "language_recall_at_3"
                    ]
                ),
            }

    comparison_file = (
        OUTPUT_DIR
        / "rich_representation_comparison.json"
    )

    with comparison_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            comparison,
            file,
            ensure_ascii=False,
            indent=2,
        )

    # ========================================================
    # Print final comparison
    # ========================================================

    print("\n" + "=" * 75)
    print(
        "FINAL RICH REPRESENTATION COMPARISON"
    )
    print("=" * 75)

    for representation_label, model_results in (
        comparison.items()
    ):

        print(
            f"\n{representation_label}"
        )

        for model_label, metrics in (
            model_results.items()
        ):

            print(
                f"\n  {model_label}"
            )

            print(
                f"    P@3 : "
                f"{metrics['P@3']:.4f}"
            )

            print(
                f"    R@3 : "
                f"{metrics['R@3']:.4f}"
            )

            print(
                f"    F1@3: "
                f"{metrics['F1@3']:.4f}"
            )

            print(
                f"    MRR : "
                f"{metrics['MRR']:.4f}"
            )

            print(
                "    Recall@3:"
            )

            for language, value in (
                metrics[
                    "language_recall_at_3"
                ].items()
            ):

                print(
                    f"      {language}: "
                    f"{value:.4f}"
                )

    print(
        f"\nComparison saved to:"
        f"\n{comparison_file}"
    )

    print(
        "\nRich representation evaluation "
        "completed successfully."
    )


if __name__ == "__main__":
    main()