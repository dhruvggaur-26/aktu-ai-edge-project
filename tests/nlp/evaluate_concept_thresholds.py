import json
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from concept_taxonomy import CONCEPT_TAXONOMY


# ============================================================
# Configuration
# ============================================================

DATA_FILE = Path("data/final/concept_evaluation_annotated.jsonl")

MODELS = {
    "IndicSBERT": "l3cube-pune/indic-sentence-similarity-sbert",
    "Multilingual-MPNet": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "Multilingual-E5": "intfloat/multilingual-e5-base",
}

THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75]

CHUNK_SIZE = 1800
CHUNK_OVERLAP = 200


# ============================================================
# Helpers
# ============================================================

def load_records():
    records = []

    with DATA_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    return records


def chunk_text(text):
    if len(text) <= CHUNK_SIZE:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        chunks.append(text[start:end])

        if end == len(text):
            break

        start = end - CHUNK_OVERLAP

    return chunks


def get_concept_texts():
    return [
        concept["description"]
        for concept in CONCEPT_TAXONOMY.values()
    ]


def get_concept_names():
    return [
        concept["name"]
        for concept in CONCEPT_TAXONOMY.values()
    ]

def encode_document(model, text, model_name):
    chunks = chunk_text(text)

    if model_name == "Multilingual-E5":
        chunks = [f"query: {chunk}" for chunk in chunks]

    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    # Mean pooling over chunks
    embedding = np.mean(embeddings, axis=0)

    # Re-normalize after mean pooling
    norm = np.linalg.norm(embedding)

    if norm > 0:
        embedding = embedding / norm

    return embedding


def encode_concepts(model, model_name):
    concept_texts = get_concept_texts()

    if model_name == "Multilingual-E5":
        concept_texts = [
            f"passage: {text}"
            for text in concept_texts
        ]

    embeddings = model.encode(
        concept_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    return embeddings


# ============================================================
# Threshold Evaluation
# ============================================================

def evaluate_thresholds(records, scores, model_name):
    concept_names = get_concept_names()

    results = []

    for threshold in THRESHOLDS:

        total_tp = 0
        total_fp = 0
        total_fn = 0

        language_stats = {
            "en": {"tp": 0, "fp": 0, "fn": 0},
            "hi": {"tp": 0, "fp": 0, "fn": 0},
            "mr": {"tp": 0, "fp": 0, "fn": 0},
        }

        predicted_counts = []

        for i, record in enumerate(records):

            expected = set(record["Expected_Concepts"])

            predicted = {
                concept_names[j]
                for j, score in enumerate(scores[i])
                if score >= threshold
            }

            predicted_counts.append(len(predicted))

            tp = len(expected & predicted)
            fp = len(predicted - expected)
            fn = len(expected - predicted)

            total_tp += tp
            total_fp += fp
            total_fn += fn

            language = record["Language"]

            if language in language_stats:
                language_stats[language]["tp"] += tp
                language_stats[language]["fp"] += fp
                language_stats[language]["fn"] += fn

        # Micro precision / recall / F1
        precision = (
            total_tp / (total_tp + total_fp)
            if (total_tp + total_fp) > 0
            else 0.0
        )

        recall = (
            total_tp / (total_tp + total_fn)
            if (total_tp + total_fn) > 0
            else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        language_results = {}

        for language, stats in language_stats.items():

            tp = stats["tp"]
            fp = stats["fp"]
            fn = stats["fn"]

            lang_precision = (
                tp / (tp + fp)
                if (tp + fp) > 0
                else 0.0
            )

            lang_recall = (
                tp / (tp + fn)
                if (tp + fn) > 0
                else 0.0
            )

            lang_f1 = (
                2 * lang_precision * lang_recall /
                (lang_precision + lang_recall)
                if (lang_precision + lang_recall) > 0
                else 0.0
            )

            language_results[language] = {
                "precision": round(lang_precision, 4),
                "recall": round(lang_recall, 4),
                "f1": round(lang_f1, 4),
            }

        results.append({
            "threshold": threshold,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "average_concepts_per_document": round(
                float(np.mean(predicted_counts)),
                4,
            ),
            "documents_with_zero_concepts": sum(
                1 for count in predicted_counts if count == 0
            ),
            "language_results": language_results,
        })

    return results


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("CONCEPT DISCOVERY THRESHOLD EVALUATION")
    print("=" * 70)

    records = load_records()

    print(f"\nLoaded records: {len(records)}")
    print(f"Concepts       : {len(CONCEPT_TAXONOMY)}")
    print(f"Thresholds     : {THRESHOLDS}")

    concept_embeddings_cache = {}

    for model_name, model_path in MODELS.items():

        print("\n" + "=" * 70)
        print(f"MODEL: {model_name}")
        print(f"Path : {model_path}")
        print("=" * 70)

        start_time = time.time()

        print("\nLoading model...")

        model = SentenceTransformer(model_path)

        print("Model loaded.")

        print("\nEncoding concepts...")

        concept_embeddings = encode_concepts(
            model,
            model_name,
        )

        print(
            f"Concept embeddings shape: "
            f"{concept_embeddings.shape}"
        )

        print("\nEncoding documents...")

        document_embeddings = []

        for i, record in enumerate(records, start=1):

            embedding = encode_document(
                model,
                record["Text"],
                model_name,
            )

            document_embeddings.append(embedding)

            if i % 10 == 0 or i == len(records):
                print(
                    f"  Processed {i}/{len(records)}"
                )

        document_embeddings = np.vstack(
            document_embeddings
        )

        print("\nCalculating similarity matrix...")

        similarity_matrix = cosine_similarity(
            document_embeddings,
            concept_embeddings,
        )

        print(
            f"Similarity matrix shape: "
            f"{similarity_matrix.shape}"
        )

        print("\nEvaluating thresholds...")

        threshold_results = evaluate_thresholds(
            records,
            similarity_matrix,
            model_name,
        )

        elapsed = time.time() - start_time

        print("\n" + "-" * 70)
        print(f"{'Threshold':<12}"
              f"{'Precision':<12}"
              f"{'Recall':<12}"
              f"{'F1':<12}"
              f"{'Avg Concepts':<15}"
              f"{'Zero Docs':<10}")
        print("-" * 70)

        for result in threshold_results:

            print(
                f"{result['threshold']:<12.2f}"
                f"{result['precision']:<12.4f}"
                f"{result['recall']:<12.4f}"
                f"{result['f1']:<12.4f}"
                f"{result['average_concepts_per_document']:<15.4f}"
                f"{result['documents_with_zero_concepts']:<10}"
            )

        print("-" * 70)

        print("\nLanguage-wise results:")

        for result in threshold_results:

            print(
                f"\nThreshold {result['threshold']:.2f}"
            )

            for language, stats in result[
                "language_results"
            ].items():

                print(
                    f"  {language}: "
                    f"P={stats['precision']:.4f}, "
                    f"R={stats['recall']:.4f}, "
                    f"F1={stats['f1']:.4f}"
                )

        output_dir = Path(
            "data/final/concept_model_evaluation"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_file = output_dir / (
            model_name.lower()
            .replace(" ", "_")
            .replace("-", "_")
            + "_thresholds.json"
        )

        output_data = {
            "model_name": model_name,
            "model_path": model_path,
            "records": len(records),
            "concepts": len(CONCEPT_TAXONOMY),
            "thresholds": THRESHOLDS,
            "results": threshold_results,
            "elapsed_seconds": round(elapsed, 2),
        }

        with output_file.open(
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                output_data,
                f,
                ensure_ascii=False,
                indent=2,
            )

        print(
            f"\nSaved: {output_file}"
        )

        del model

    print("\n" + "=" * 70)
    print("THRESHOLD EVALUATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()