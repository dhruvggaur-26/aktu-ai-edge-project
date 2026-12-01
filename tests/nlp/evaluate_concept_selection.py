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

DATA_FILE = Path(
    "data/final/concept_evaluation_annotated.jsonl"
)

MODELS = {
    "IndicSBERT": "l3cube-pune/indic-sentence-similarity-sbert",
    "Multilingual-MPNet":
        "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "Multilingual-E5":
        "intfloat/multilingual-e5-base",
}

CHUNK_SIZE = 1800
CHUNK_OVERLAP = 200

# Fixed Top-K strategies
TOP_K_VALUES = [1, 2, 3, 4]

# Relative-to-top-score strategies
RELATIVE_RATIOS = [0.90, 0.85, 0.80, 0.75]

# Score-gap strategies
GAP_THRESHOLDS = [0.03, 0.05, 0.08, 0.10]

# Safety cap for adaptive strategies
MAX_CONCEPTS = 4


# ============================================================
# Data Loading
# ============================================================

def load_records():
    records = []

    with DATA_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line:
                records.append(json.loads(line))

    return records


# ============================================================
# Text Chunking
# ============================================================

def chunk_text(text):
    if len(text) <= CHUNK_SIZE:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = min(
            start + CHUNK_SIZE,
            len(text)
        )

        chunks.append(text[start:end])

        if end == len(text):
            break

        start = end - CHUNK_OVERLAP

    return chunks


# ============================================================
# Taxonomy Helpers
# ============================================================

def get_concept_names():
    return [
        concept["name"]
        for concept in CONCEPT_TAXONOMY.values()
    ]


def get_concept_texts():
    return [
        concept["description"]
        for concept in CONCEPT_TAXONOMY.values()
    ]


# ============================================================
# Embedding
# ============================================================

def encode_document(
    model,
    text,
    model_name
):
    chunks = chunk_text(text)

    if model_name == "Multilingual-E5":
        chunks = [
            f"query: {chunk}"
            for chunk in chunks
        ]

    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    # Mean pooling across chunks
    embedding = np.mean(
        embeddings,
        axis=0
    )

    # Re-normalize
    norm = np.linalg.norm(embedding)

    if norm > 0:
        embedding = embedding / norm

    return embedding


def encode_concepts(
    model,
    model_name
):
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
# Selection Strategies
# ============================================================

def select_top_k(
    ranked_indices,
    scores,
    k
):
    selected = ranked_indices[:k]

    return list(selected)


def select_relative(
    ranked_indices,
    scores,
    ratio,
    max_concepts
):
    if len(ranked_indices) == 0:
        return []

    top_score = scores[ranked_indices[0]]

    selected = []

    for index in ranked_indices:

        score = scores[index]

        if score >= top_score * ratio:
            selected.append(index)

        if len(selected) >= max_concepts:
            break

    return selected


def select_by_gap(
    ranked_indices,
    scores,
    gap_threshold,
    max_concepts
):
    if len(ranked_indices) == 0:
        return []

    selected = [ranked_indices[0]]

    for position in range(
        1,
        len(ranked_indices)
    ):

        previous_index = ranked_indices[
            position - 1
        ]

        current_index = ranked_indices[
            position
        ]

        previous_score = scores[
            previous_index
        ]

        current_score = scores[
            current_index
        ]

        gap = (
            previous_score -
            current_score
        )

        if gap > gap_threshold:
            break

        selected.append(
            current_index
        )

        if len(selected) >= max_concepts:
            break

    return selected


def select_hybrid(
    ranked_indices,
    scores,
    ratio,
    gap_threshold,
    max_concepts
):
    if len(ranked_indices) == 0:
        return []

    top_score = scores[
        ranked_indices[0]
    ]

    selected = [
        ranked_indices[0]
    ]

    for position in range(
        1,
        len(ranked_indices)
    ):

        previous_index = ranked_indices[
            position - 1
        ]

        current_index = ranked_indices[
            position
        ]

        previous_score = scores[
            previous_index
        ]

        current_score = scores[
            current_index
        ]

        relative_ok = (
            current_score >=
            top_score * ratio
        )

        gap = (
            previous_score -
            current_score
        )

        gap_ok = (
            gap <= gap_threshold
        )

        # Both conditions must hold
        if not relative_ok:
            break

        if not gap_ok:
            break

        selected.append(
            current_index
        )

        if len(selected) >= max_concepts:
            break

    return selected


# ============================================================
# Evaluation
# ============================================================

def calculate_metrics(
    records,
    similarity_matrix,
    strategy_name,
    selector
):
    concept_names = get_concept_names()

    total_tp = 0
    total_fp = 0
    total_fn = 0

    predicted_counts = []

    language_stats = {
        "en": {
            "tp": 0,
            "fp": 0,
            "fn": 0,
        },
        "hi": {
            "tp": 0,
            "fp": 0,
            "fn": 0,
        },
        "mr": {
            "tp": 0,
            "fp": 0,
            "fn": 0,
        },
    }

    zero_concept_docs = 0

    for i, record in enumerate(records):

        scores = similarity_matrix[i]

        ranked_indices = np.argsort(
            scores
        )[::-1]

        selected_indices = selector(
            ranked_indices,
            scores
        )

        predicted = {
            concept_names[index]
            for index in selected_indices
        }

        expected = set(
            record["Expected_Concepts"]
        )

        predicted_counts.append(
            len(predicted)
        )

        if len(predicted) == 0:
            zero_concept_docs += 1

        tp = len(
            expected & predicted
        )

        fp = len(
            predicted - expected
        )

        fn = len(
            expected - predicted
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn

        language = record["Language"]

        if language in language_stats:
            language_stats[language]["tp"] += tp
            language_stats[language]["fp"] += fp
            language_stats[language]["fn"] += fn

    precision = (
        total_tp /
        (total_tp + total_fp)
        if total_tp + total_fp > 0
        else 0.0
    )

    recall = (
        total_tp /
        (total_tp + total_fn)
        if total_tp + total_fn > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall /
        (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    language_results = {}

    for language, stats in language_stats.items():

        tp = stats["tp"]
        fp = stats["fp"]
        fn = stats["fn"]

        lang_precision = (
            tp / (tp + fp)
            if tp + fp > 0
            else 0.0
        )

        lang_recall = (
            tp / (tp + fn)
            if tp + fn > 0
            else 0.0
        )

        lang_f1 = (
            2 * lang_precision * lang_recall /
            (lang_precision + lang_recall)
            if lang_precision + lang_recall > 0
            else 0.0
        )

        language_results[language] = {
            "precision": round(
                lang_precision,
                4
            ),
            "recall": round(
                lang_recall,
                4
            ),
            "f1": round(
                lang_f1,
                4
            ),
        }

    return {
        "strategy": strategy_name,
        "precision": round(
            precision,
            4
        ),
        "recall": round(
            recall,
            4
        ),
        "f1": round(
            f1,
            4
        ),
        "average_concepts_per_document":
            round(
                float(
                    np.mean(
                        predicted_counts
                    )
                ),
                4
            ),
        "zero_concept_documents":
            zero_concept_docs,
        "language_results":
            language_results,
    }


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 72)
    print("CONCEPT SELECTION STRATEGY EVALUATION")
    print("=" * 72)

    records = load_records()

    concept_names = get_concept_names()

    print(
        f"\nLoaded records : {len(records)}"
    )

    print(
        f"Concepts       : {len(concept_names)}"
    )

    print(
        f"Max concepts   : {MAX_CONCEPTS}"
    )

    all_model_results = {}

    for model_name, model_path in MODELS.items():

        print("\n" + "=" * 72)
        print(
            f"MODEL: {model_name}"
        )
        print(
            f"Path : {model_path}"
        )
        print("=" * 72)

        start_time = time.time()

        print("\nLoading model...")

        model = SentenceTransformer(
            model_path
        )

        print("Model loaded.")

        print("\nEncoding concepts...")

        concept_embeddings = encode_concepts(
            model,
            model_name
        )

        print(
            "Concept embedding shape:",
            concept_embeddings.shape
        )

        print("\nEncoding documents...")

        document_embeddings = []

        for i, record in enumerate(
            records,
            start=1
        ):

            embedding = encode_document(
                model,
                record["Text"],
                model_name
            )

            document_embeddings.append(
                embedding
            )

            if (
                i % 10 == 0
                or i == len(records)
            ):
                print(
                    f"  Processed "
                    f"{i}/{len(records)}"
                )

        document_embeddings = np.vstack(
            document_embeddings
        )

        print(
            "\nCalculating similarity matrix..."
        )

        similarity_matrix = cosine_similarity(
            document_embeddings,
            concept_embeddings
        )

        print(
            "Similarity matrix shape:",
            similarity_matrix.shape
        )

        # ----------------------------------------------------
        # Build strategies
        # ----------------------------------------------------

        strategies = []

        # Fixed Top-K
        for k in TOP_K_VALUES:

            strategies.append(
                (
                    f"Top-{k}",
                    lambda ranked, scores, k=k:
                        select_top_k(
                            ranked,
                            scores,
                            k
                        )
                )
            )

        # Relative score strategies
        for ratio in RELATIVE_RATIOS:

            strategies.append(
                (
                    f"Relative-{ratio:.2f}",
                    lambda ranked, scores,
                           ratio=ratio:
                        select_relative(
                            ranked,
                            scores,
                            ratio,
                            MAX_CONCEPTS
                        )
                )
            )

        # Score-gap strategies
        for gap in GAP_THRESHOLDS:

            strategies.append(
                (
                    f"Gap-{gap:.2f}",
                    lambda ranked, scores,
                           gap=gap:
                        select_by_gap(
                            ranked,
                            scores,
                            gap,
                            MAX_CONCEPTS
                        )
                )
            )

        # Hybrid strategies
        hybrid_configs = [
            (0.90, 0.05),
            (0.85, 0.05),
            (0.85, 0.08),
            (0.80, 0.08),
            (0.80, 0.10),
        ]

        for ratio, gap in hybrid_configs:

            strategies.append(
                (
                    f"Hybrid-R{ratio:.2f}-G{gap:.2f}",
                    lambda ranked, scores,
                           ratio=ratio,
                           gap=gap:
                        select_hybrid(
                            ranked,
                            scores,
                            ratio,
                            gap,
                            MAX_CONCEPTS
                        )
                )
            )

        # ----------------------------------------------------
        # Evaluate
        # ----------------------------------------------------

        results = []

        print("\n" + "-" * 100)

        print(
            f"{'Strategy':<25}"
            f"{'Precision':<12}"
            f"{'Recall':<12}"
            f"{'F1':<12}"
            f"{'Avg Concepts':<15}"
            f"{'Zero Docs':<10}"
        )

        print("-" * 100)

        for strategy_name, selector in strategies:

            metrics = calculate_metrics(
                records,
                similarity_matrix,
                strategy_name,
                selector
            )

            results.append(metrics)

            print(
                f"{strategy_name:<25}"
                f"{metrics['precision']:<12.4f}"
                f"{metrics['recall']:<12.4f}"
                f"{metrics['f1']:<12.4f}"
                f"{metrics['average_concepts_per_document']:<15.4f}"
                f"{metrics['zero_concept_documents']:<10}"
            )

        print("-" * 100)

        # ----------------------------------------------------
        # Language results
        # ----------------------------------------------------

        print("\nLanguage-wise results:")

        for metrics in results:

            print(
                f"\n{metrics['strategy']}"
            )

            for language, stats in (
                metrics["language_results"]
                .items()
            ):

                print(
                    f"  {language}: "
                    f"P={stats['precision']:.4f}, "
                    f"R={stats['recall']:.4f}, "
                    f"F1={stats['f1']:.4f}"
                )

        elapsed = time.time() - start_time

        model_result = {
            "model_name": model_name,
            "model_path": model_path,
            "records": len(records),
            "concepts": len(concept_names),
            "max_concepts": MAX_CONCEPTS,
            "results": results,
            "elapsed_seconds": round(
                elapsed,
                2
            ),
        }

        all_model_results[
            model_name
        ] = model_result

        output_dir = Path(
            "data/final/concept_model_evaluation"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        output_file = (
            output_dir /
            (
                model_name.lower()
                .replace(" ", "_")
                .replace("-", "_")
                + "_selection.json"
            )
        )

        with output_file.open(
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                model_result,
                f,
                ensure_ascii=False,
                indent=2
            )

        print(
            f"\nSaved: {output_file}"
        )

        del model

    # ========================================================
    # Combined comparison
    # ========================================================

    combined_file = Path(
        "data/final/concept_model_evaluation/"
        "selection_strategy_comparison.json"
    )

    with combined_file.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            all_model_results,
            f,
            ensure_ascii=False,
            indent=2
        )

    print(
        f"\nSaved: {combined_file}"
    )

    # ========================================================
    # Final summary
    # ========================================================

    print("\n" + "=" * 72)
    print("SELECTION STRATEGY EVALUATION COMPLETE")
    print("=" * 72)

    print(
        "\nImportant:"
        "\nDo NOT freeze a model or strategy from this"
        "\nexperiment alone. We will inspect the results"
        "\nand error patterns first."
    )


if __name__ == "__main__":
    main()