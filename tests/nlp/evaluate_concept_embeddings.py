"""
Concept Embedding Model Evaluation
===================================

Evaluates candidate multilingual embedding models on the
60-record manually annotated Concept Discovery evaluation set.

Models:
1. l3cube-pune/indic-sentence-similarity-sbert
2. sentence-transformers/paraphrase-multilingual-mpnet-base-v2
3. intfloat/multilingual-e5-base

Evaluation:
- Precision@K
- Recall@K
- F1@K
- Hit@K
- Mean Reciprocal Rank
- Language-wise Recall@3
- False-positive analysis

The original datasets are never modified.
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
    "data/final/concept_model_evaluation"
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

TOP_K_VALUES = [1, 3, 5]

CHUNK_SIZE = 1800
CHUNK_OVERLAP = 200

RANDOM_SEED = 42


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

def format_document_for_model(
    text,
    model_name
):

    if model_name == "Multilingual-E5":

        return [
            f"query: {chunk}"
            for chunk in chunk_text(text)
        ]

    return chunk_text(text)


def format_concept_for_model(
    concept_name,
    concept_info,
    model_name
):

    concept_text = (
        f"{concept_name}. "
        f"{concept_info['description']}"
    )

    if model_name == "Multilingual-E5":

        return f"passage: {concept_text}"

    return concept_text


# ============================================================
# Encode document
# ============================================================

def encode_document(
    model,
    text,
    model_name
):

    chunks = format_document_for_model(
        text,
        model_name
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

    # Mean pooling across chunks
    document_embedding = np.mean(
        embeddings,
        axis=0
    )

    # Normalize final document vector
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
# Encode concepts
# ============================================================

def encode_concepts(
    model,
    taxonomy,
    model_name
):

    concept_ids = list(
        taxonomy.keys()
    )

    concept_texts = [
        format_concept_for_model(
            taxonomy[concept_id]["name"],
            taxonomy[concept_id],
            model_name
        )
        for concept_id in concept_ids
    ]

    embeddings = model.encode(
        concept_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    return (
        concept_ids,
        embeddings
    )


# ============================================================
# Ranking
# ============================================================

def rank_concepts(
    document_embedding,
    concept_ids,
    concept_embeddings
):

    similarities = (
        concept_embeddings
        @ document_embedding
    )

    ranked_indices = np.argsort(
        -similarities
    )

    ranked = []

    for index in ranked_indices:

        ranked.append({
            "concept_id": concept_ids[index],
            "score": float(
                similarities[index]
            )
        })

    return ranked


# ============================================================
# Metrics
# ============================================================

def calculate_metrics(
    ranked_concepts,
    expected_names,
    taxonomy,
    k
):

    expected_ids = set()

    name_to_id = {
        info["name"]: concept_id
        for concept_id, info
        in taxonomy.items()
    }

    for name in expected_names:

        if name not in name_to_id:
            raise ValueError(
                f"Unknown concept: {name}"
            )

        expected_ids.add(
            name_to_id[name]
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

    name_to_id = {
        info["name"]: concept_id
        for concept_id, info
        in taxonomy.items()
    }

    expected_ids = {
        name_to_id[name]
        for name in expected_names
    }

    for rank, item in enumerate(
        ranked_concepts,
        start=1
    ):

        if item["concept_id"] in expected_ids:

            return 1.0 / rank

    return 0.0


# ============================================================
# Main evaluation
# ============================================================

def main():

    print("=" * 70)
    print("Concept Embedding Model Evaluation")
    print("=" * 70)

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

    all_model_results = {}

    for model_label, model_name in MODELS.items():

        print("\n" + "=" * 70)
        print(
            f"Model: {model_label}"
        )
        print(
            f"Name : {model_name}"
        )
        print("=" * 70)

        print("\nLoading model...")

        model = SentenceTransformer(
            model_name,
            device="cpu"
        )

        print("Model loaded.")

        print("Encoding taxonomy concepts...")

        (
            concept_ids,
            concept_embeddings
        ) = encode_concepts(
            model,
            taxonomy,
            model_label
        )

        print(
            f"Encoded concepts: {len(concept_ids)}"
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
                concept_embeddings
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
                })

            model_results.append({
                "ID": record_id,
                "language": language,
                "expected_concepts": expected,
                "metrics": metrics,
                "reciprocal_rank": rr,
                "top_predictions": top_predictions,
            })

            if index % 10 == 0:

                print(
                    f"Processed: "
                    f"{index}/{len(records)}"
                )

        # ----------------------------------------------------
        # Aggregate metrics
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # Language-wise Recall@3
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # Save model result
        # ----------------------------------------------------

        output_file = (
            OUTPUT_DIR
            / f"{model_label.lower().replace('-', '_')}.json"
        )

        with output_file.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                {
                    "model": model_name,
                    "summary": summary,
                    "records": model_results,
                },
                file,
                ensure_ascii=False,
                indent=2,
            )

        all_model_results[
            model_label
        ] = summary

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
            language_recall_at_3.items()
        ):

            print(
                f"  {language}: {value:.4f}"
            )

        print(
            f"\nSaved: {output_file}"
        )

        del model

    # ========================================================
    # Final comparison
    # ========================================================

    comparison_file = (
        OUTPUT_DIR
        / "model_comparison.json"
    )

    with comparison_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_model_results,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\n" + "=" * 70)
    print("FINAL MODEL COMPARISON")
    print("=" * 70)

    for model_label, summary in (
        all_model_results.items()
    ):

        print(
            f"\n{model_label}"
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

    print(
        f"\nComparison saved to:"
        f"\n{comparison_file}"
    )

    print(
        "\nEvaluation completed successfully."
    )


if __name__ == "__main__":
    main()