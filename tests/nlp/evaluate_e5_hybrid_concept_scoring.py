"""
E5 Hybrid Concept Scoring Evaluation
====================================

Evaluates hybrid concept scoring using:

    final_score =
        description_weight * description_score
        +
        include_weight * include_score

Tested configurations:

1. 0.8 Description + 0.2 Include
2. 0.7 Description + 0.3 Include
3. 0.6 Description + 0.4 Include

Model:
    intfloat/multilingual-e5-base

Evaluation set:
    60 manually annotated records

The original dataset and previous evaluation results
are never modified.
"""

import json
import re
from collections import Counter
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

OUTPUT_FILE = (
    OUTPUT_DIR /
    "e5_hybrid_scoring_comparison.json"
)


# ============================================================
# Model
# ============================================================

MODEL_NAME = (
    "intfloat/multilingual-e5-base"
)

MODEL_LABEL = "Multilingual-E5"


# ============================================================
# Hybrid configurations
# ============================================================

HYBRID_CONFIGS = {
    "0.8D_0.2I": {
        "description_weight": 0.8,
        "include_weight": 0.2,
    },

    "0.7D_0.3I": {
        "description_weight": 0.7,
        "include_weight": 0.3,
    },

    "0.6D_0.4I": {
        "description_weight": 0.6,
        "include_weight": 0.4,
    },
}


# ============================================================
# Evaluation settings
# ============================================================

TOP_K_VALUES = [1, 2, 3, 5]

CHUNK_SIZE = 1800
CHUNK_OVERLAP = 200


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

    spec = (
        importlib.util.spec_from_file_location(
            "concept_taxonomy",
            TAXONOMY_FILE
        )
    )

    module = (
        importlib.util.module_from_spec(
            spec
        )
    )

    spec.loader.exec_module(
        module
    )

    module.validate_taxonomy()

    return module.CONCEPT_TAXONOMY


# ============================================================
# Text cleaning
# ============================================================

def clean_text(text):

    if not isinstance(
        text,
        str
    ):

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

    text = clean_text(
        text
    )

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

        chunk = text[
            start:end
        ].strip()

        if chunk:

            chunks.append(
                chunk
            )

        if end >= text_length:

            break

        start = (
            end -
            overlap
        )

    return chunks


# ============================================================
# E5 document formatting
# ============================================================

def format_document(
    text
):

    chunks = chunk_text(
        text
    )

    return [
        f"query: {chunk}"
        for chunk in chunks
    ]


# ============================================================
# E5 concept formatting
# ============================================================

def build_description_text(
    concept_name,
    concept_info
):

    return (
        f"{concept_name}. "
        f"{concept_info['description']}"
    )


def build_include_text(
    concept_name,
    concept_info
):

    include_terms = ", ".join(
        concept_info["include"]
    )

    return (
        f"{concept_name}. "
        f"Relevant examples include: "
        f"{include_terms}."
    )


def format_concept(
    text
):

    return f"passage: {text}"


# ============================================================
# Encode documents
# ============================================================

def encode_documents(
    model,
    records
):

    embeddings = []

    for index, record in enumerate(
        records,
        start=1
    ):

        chunks = format_document(
            record["Text"]
        )

        if not chunks:

            raise ValueError(
                f"Empty text for "
                f"record {record['ID']}"
            )

        chunk_embeddings = (
            model.encode(
                chunks,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        )

        document_embedding = (
            np.mean(
                chunk_embeddings,
                axis=0
            )
        )

        norm = np.linalg.norm(
            document_embedding
        )

        if norm == 0:

            raise ValueError(
                f"Zero embedding for "
                f"record {record['ID']}"
            )

        document_embedding = (
            document_embedding /
            norm
        )

        embeddings.append(
            document_embedding
        )

        if (
            index % 10 == 0
            or index == len(records)
        ):

            print(
                f"  Documents encoded: "
                f"{index}/{len(records)}"
            )

    return np.vstack(
        embeddings
    )


# ============================================================
# Encode concept representations
# ============================================================

def encode_concept_embeddings(
    model,
    taxonomy
):

    concept_ids = list(
        taxonomy.keys()
    )

    description_texts = []
    include_texts = []

    for concept_id in concept_ids:

        concept_info = taxonomy[
            concept_id
        ]

        concept_name = (
            concept_info["name"]
        )

        description_texts.append(
            format_concept(
                build_description_text(
                    concept_name,
                    concept_info
                )
            )
        )

        include_texts.append(
            format_concept(
                build_include_text(
                    concept_name,
                    concept_info
                )
            )
        )

    print(
        "\nEncoding description "
        "representations..."
    )

    description_embeddings = (
        model.encode(
            description_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    )

    print(
        "Encoding include "
        "representations..."
    )

    include_embeddings = (
        model.encode(
            include_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    )

    return (
        concept_ids,
        description_embeddings,
        include_embeddings
    )


# ============================================================
# Ranking
# ============================================================

def rank_concepts(
    document_embedding,
    concept_ids,
    description_embeddings,
    include_embeddings,
    description_weight,
    include_weight
):

    description_scores = (
        description_embeddings
        @ document_embedding
    )

    include_scores = (
        include_embeddings
        @ document_embedding
    )

    final_scores = (
        description_weight
        * description_scores
        +
        include_weight
        * include_scores
    )

    ranked_indices = np.argsort(
        -final_scores
    )

    ranked = []

    for index in ranked_indices:

        ranked.append({

            "concept_id":
                concept_ids[index],

            "score":
                float(
                    final_scores[index]
                ),

            "description_score":
                float(
                    description_scores[index]
                ),

            "include_score":
                float(
                    include_scores[index]
                ),
        })

    return ranked


# ============================================================
# Expected concept IDs
# ============================================================

def expected_ids(
    expected_names,
    taxonomy
):

    name_to_id = {
        info["name"]: concept_id
        for concept_id, info
        in taxonomy.items()
    }

    result = set()

    for name in expected_names:

        if name not in name_to_id:

            raise ValueError(
                f"Unknown concept: "
                f"{name}"
            )

        result.add(
            name_to_id[name]
        )

    return result


# ============================================================
# Metrics
# ============================================================

def calculate_metrics(
    ranked,
    expected_names,
    taxonomy,
    k
):

    expected = expected_ids(
        expected_names,
        taxonomy
    )

    predicted = {
        item["concept_id"]
        for item in ranked[:k]
    }

    true_positives = len(
        expected &
        predicted
    )

    precision = (
        true_positives / k
        if k
        else 0.0
    )

    recall = (
        true_positives /
        len(expected)
        if expected
        else 0.0
    )

    if (
        precision +
        recall
    ) == 0:

        f1 = 0.0

    else:

        f1 = (
            2
            * precision
            * recall
            /
            (
                precision +
                recall
            )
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
# Reciprocal rank
# ============================================================

def reciprocal_rank(
    ranked,
    expected_names,
    taxonomy
):

    expected = expected_ids(
        expected_names,
        taxonomy
    )

    for rank, item in enumerate(
        ranked,
        start=1
    ):

        if (
            item["concept_id"]
            in expected
        ):

            return (
                1.0 /
                rank
            )

    return 0.0


# ============================================================
# Aggregate summary
# ============================================================

def aggregate_summary(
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
                result[
                    "metrics"
                ][key][metric]
                for result
                in model_results
            ]

            summary[key][metric] = (
                float(
                    np.mean(
                        values
                    )
                )
            )

    summary["MRR"] = float(
        np.mean([
            result[
                "reciprocal_rank"
            ]
            for result
            in model_results
        ])
    )

    language_recall = {}

    for language in sorted(
        language_counts
    ):

        values = [
            result[
                "metrics"
            ]["@3"]["recall"]
            for result
            in model_results
            if result[
                "language"
            ] == language
        ]

        language_recall[
            language
        ] = (
            float(
                np.mean(values)
            )
            if values
            else 0.0
        )

    summary[
        "language_recall_at_3"
    ] = language_recall

    return summary


# ============================================================
# Focus concept analysis
# ============================================================

FOCUS_CONCEPTS = [

    "Tribal Development",

    "Culture & Heritage",

    "Social Welfare & Inclusion",

    "Education",

    "Economy & Finance",

    "Governance & Public Administration",

    "Defence & Security",

    "International Relations & Diplomacy",
]


def calculate_focus_stats(
    model_results
):

    stats = {
        concept: {
            "expected": 0,
            "correct_at_3": 0,
            "missed_at_3": 0,
            "false_positive_at_3": 0,
        }
        for concept
        in FOCUS_CONCEPTS
    }

    for result in model_results:

        expected = set(
            result[
                "expected_concepts"
            ]
        )

        predicted = set(
            item["concept"]
            for item in result[
                "top_predictions"
            ][:3]
        )

        for concept in FOCUS_CONCEPTS:

            if concept in expected:

                stats[
                    concept
                ]["expected"] += 1

                if concept in predicted:

                    stats[
                        concept
                    ]["correct_at_3"] += 1

                else:

                    stats[
                        concept
                    ]["missed_at_3"] += 1

            if (
                concept in predicted
                and concept not in expected
            ):

                stats[
                    concept
                ]["false_positive_at_3"] += 1

    return stats


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 75)
    print(
        "E5 HYBRID CONCEPT SCORING"
    )
    print("=" * 75)

    records = load_jsonl(
        DATA_FILE
    )

    taxonomy = load_taxonomy()

    print(
        f"\nEvaluation records : "
        f"{len(records)}"
    )

    print(
        f"Concept taxonomy   : "
        f"{len(taxonomy)}"
    )

    if len(records) != 60:

        raise ValueError(
            "Expected exactly "
            "60 evaluation records."
        )

    language_counts = Counter(
        record["Language"]
        for record in records
    )

    print(
        "\nLanguage distribution:"
    )

    for language, count in sorted(
        language_counts.items()
    ):

        print(
            f"  {language}: {count}"
        )

    # ========================================================
    # Load E5
    # ========================================================

    print("\n" + "=" * 75)
    print(
        "Loading Multilingual-E5..."
    )
    print("=" * 75)

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    print(
        "Model loaded."
    )

    # ========================================================
    # Encode documents
    # ========================================================

    print("\n" + "=" * 75)
    print(
        "Encoding documents..."
    )
    print("=" * 75)

    document_embeddings = (
        encode_documents(
            model,
            records
        )
    )

    # ========================================================
    # Encode concepts
    # ========================================================

    print("\n" + "=" * 75)
    print(
        "Encoding concept representations..."
    )
    print("=" * 75)

    (
        concept_ids,
        description_embeddings,
        include_embeddings
    ) = encode_concept_embeddings(
        model,
        taxonomy
    )

    del model

    # ========================================================
    # Evaluate configurations
    # ========================================================

    all_results = {}

    for config_name, config in (
        HYBRID_CONFIGS.items()
    ):

        description_weight = (
            config[
                "description_weight"
            ]
        )

        include_weight = (
            config[
                "include_weight"
            ]
        )

        print("\n" + "=" * 75)

        print(
            f"CONFIGURATION: "
            f"{config_name}"
        )

        print(
            f"Description weight: "
            f"{description_weight}"
        )

        print(
            f"Include weight    : "
            f"{include_weight}"
        )

        print("=" * 75)

        model_results = []

        for index, record in enumerate(
            records,
            start=1
        ):

            ranked = rank_concepts(
                document_embeddings[
                    index - 1
                ],

                concept_ids,

                description_embeddings,

                include_embeddings,

                description_weight,

                include_weight
            )

            metrics = {}

            for k in TOP_K_VALUES:

                metrics[
                    f"@{k}"
                ] = calculate_metrics(
                    ranked,
                    record[
                        "Expected_Concepts"
                    ],
                    taxonomy,
                    k
                )

            rr = reciprocal_rank(
                ranked,
                record[
                    "Expected_Concepts"
                ],
                taxonomy
            )

            top_predictions = []

            for item in ranked[:5]:

                concept_id = (
                    item[
                        "concept_id"
                    ]
                )

                top_predictions.append({

                    "concept":
                        taxonomy[
                            concept_id
                        ]["name"],

                    "score":
                        item["score"],

                    "description_score":
                        item[
                            "description_score"
                        ],

                    "include_score":
                        item[
                            "include_score"
                        ],
                })

            model_results.append({

                "ID":
                    record["ID"],

                "language":
                    record["Language"],

                "expected_concepts":
                    record[
                        "Expected_Concepts"
                    ],

                "metrics":
                    metrics,

                "reciprocal_rank":
                    rr,

                "top_predictions":
                    top_predictions,
            })

        summary = aggregate_summary(
            model_results,
            language_counts
        )

        focus_stats = (
            calculate_focus_stats(
                model_results
            )
        )

        all_results[
            config_name
        ] = {

            "description_weight":
                description_weight,

            "include_weight":
                include_weight,

            "summary":
                summary,

            "focus_concepts":
                focus_stats,

            "records":
                model_results,
        }

        # ----------------------------------------------------
        # Print summary
        # ----------------------------------------------------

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

        print(
            "\nFocus concepts:"
        )

        for concept, stats in (
            focus_stats.items()
        ):

            print(
                f"\n  {concept}"
            )

            print(
                f"    Expected : "
                f"{stats['expected']}"
            )

            print(
                f"    Correct  : "
                f"{stats['correct_at_3']}"
            )

            print(
                f"    Missed   : "
                f"{stats['missed_at_3']}"
            )

            print(
                f"    FP       : "
                f"{stats['false_positive_at_3']}"
            )

    # ========================================================
    # Final comparison
    # ========================================================

    print("\n" + "=" * 75)
    print(
        "FINAL HYBRID SCORING COMPARISON"
    )
    print("=" * 75)

    for config_name, result in (
        all_results.items()
    ):

        summary = result[
            "summary"
        ]

        print(
            f"\n{config_name}"
        )

        print(
            f"  P@3 : "
            f"{summary['@3']['precision']:.4f}"
        )

        print(
            f"  R@3 : "
            f"{summary['@3']['recall']:.4f}"
        )

        print(
            f"  F1@3: "
            f"{summary['@3']['f1']:.4f}"
        )

        print(
            f"  MRR : "
            f"{summary['MRR']:.4f}"
        )

    # ========================================================
    # Save
    # ========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "model":
                    MODEL_NAME,

                "evaluation_records":
                    len(records),

                "chunk_size":
                    CHUNK_SIZE,

                "chunk_overlap":
                    CHUNK_OVERLAP,

                "configurations":
                    all_results,
            },

            file,

            ensure_ascii=False,

            indent=2
        )

    print(
        f"\nComparison saved to:"
        f"\n{OUTPUT_FILE}"
    )

    print(
        "\nHybrid scoring evaluation "
        "completed successfully."
    )


if __name__ == "__main__":
    main()