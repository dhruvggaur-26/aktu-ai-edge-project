import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = (
    BASE_DIR
    / "data"
    / "final"
    / "concept_evaluation_annotated.jsonl"
)

TAXONOMY_FILE = (
    BASE_DIR
    / "tests"
    / "nlp"
    / "concept_taxonomy.py"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "final"
    / "concept_rich_evaluation"
)

SCORES_FILE = (
    OUTPUT_DIR
    / "e5_hybrid_all_scores.json"
)

RESULTS_FILE = (
    OUTPUT_DIR
    / "e5_hybrid_adaptive_selection.json"
)


# ============================================================
# MODEL / CONFIG
# ============================================================

MODEL_NAME = "intfloat/multilingual-e5-base"

DESCRIPTION_WEIGHT = 0.6
INCLUDE_WEIGHT = 0.4

CHUNK_SIZE = 1800
CHUNK_OVERLAP = 200

TOP_K_VALUES = [1, 2, 3, 4]

RELATIVE_THRESHOLDS = [
    0.90,
    0.85,
    0.80,
    0.75,
]

GAP_THRESHOLDS = [
    0.03,
    0.05,
    0.08,
    0.10,
]

MAX_CONCEPTS = 4


# ============================================================
# TAXONOMY
# ============================================================

def load_taxonomy():

    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "concept_taxonomy",
        TAXONOMY_FILE,
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    taxonomy = module.CONCEPT_TAXONOMY

    return taxonomy


# ============================================================
# DATA LOADING
# ============================================================

def load_jsonl(path):

    records = []

    with open(path, "r", encoding="utf-8") as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            records.append(json.loads(line))

    return records


# ============================================================
# TEXT CHUNKING
# ============================================================

def chunk_text(text):

    text = str(text).strip()

    if len(text) <= CHUNK_SIZE:
        return [text]

    chunks = []

    start = 0

    while start < len(text):

        end = start + CHUNK_SIZE

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - CHUNK_OVERLAP

    return chunks


# ============================================================
# EMBEDDING HELPERS
# ============================================================

def encode_documents(model, texts):

    embeddings = []

    for idx, text in enumerate(texts, start=1):

        chunks = chunk_text(text)

        formatted = [
            f"query: {chunk}"
            for chunk in chunks
        ]

        chunk_embeddings = model.encode(
            formatted,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        document_embedding = np.mean(
            chunk_embeddings,
            axis=0,
        )

        norm = np.linalg.norm(
            document_embedding
        )

        if norm > 0:
            document_embedding = (
                document_embedding / norm
            )

        embeddings.append(document_embedding)

        if idx % 10 == 0:
            print(
                f"  Documents encoded: "
                f"{idx}/{len(texts)}"
            )

    return np.asarray(embeddings)


def encode_concepts(
    model,
    taxonomy,
):

    description_texts = []
    include_texts = []
    concept_names = []

    for concept in taxonomy.values():

        name = concept["name"]
        description = concept["description"]
        include = concept.get("include", "")

        description_texts.append(
            f"passage: {name}. {description}"
        )

        include_texts.append(
            f"passage: {name}. "
            f"Relevant examples include: {include}."
        )

        concept_names.append(name)

    description_embeddings = model.encode(
        description_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    include_embeddings = model.encode(
        include_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    return (
        concept_names,
        description_embeddings,
        include_embeddings,
    )


# ============================================================
# SCORE CALCULATION
# ============================================================

def calculate_scores(
    document_embeddings,
    description_embeddings,
    include_embeddings,
):

    description_scores = (
        document_embeddings
        @ description_embeddings.T
    )

    include_scores = (
        document_embeddings
        @ include_embeddings.T
    )

    hybrid_scores = (
        DESCRIPTION_WEIGHT * description_scores
        + INCLUDE_WEIGHT * include_scores
    )

    return (
        description_scores,
        include_scores,
        hybrid_scores,
    )


# ============================================================
# SAVE ALL SCORES
# ============================================================

def save_all_scores(
    records,
    concept_names,
    description_scores,
    include_scores,
    hybrid_scores,
):

    output_records = []

    for idx, record in enumerate(records):

        concepts = []

        for j, concept_name in enumerate(
            concept_names
        ):

            concepts.append({
                "concept": concept_name,
                "score": float(
                    hybrid_scores[idx][j]
                ),
                "description_score": float(
                    description_scores[idx][j]
                ),
                "include_score": float(
                    include_scores[idx][j]
                ),
            })

        concepts.sort(
            key=lambda x: x["score"],
            reverse=True,
        )

        output_records.append({
            "ID": record["ID"],
            "language": record.get(
                "Detected_Language",
                record.get("Language"),
            ),
            "expected_concepts": record[
                "Expected_Concepts"
            ],
            "all_concept_scores": concepts,
        })

    output = {
        "model": MODEL_NAME,
        "description_weight": DESCRIPTION_WEIGHT,
        "include_weight": INCLUDE_WEIGHT,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "records": output_records,
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        SCORES_FILE,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            output,
            f,
            ensure_ascii=False,
            indent=2,
        )


# ============================================================
# SELECTION STRATEGIES
# ============================================================

def select_top_k(scores, k):

    return scores[:k]


def select_relative(
    scores,
    ratio,
    max_concepts=MAX_CONCEPTS,
):

    if not scores:
        return []

    top_score = scores[0]["score"]

    selected = []

    threshold = top_score * ratio

    for item in scores:

        if item["score"] >= threshold:

            selected.append(item)

            if len(selected) >= max_concepts:
                break

    return selected


def select_gap(
    scores,
    gap,
    max_concepts=MAX_CONCEPTS,
):

    if not scores:
        return []

    top_score = scores[0]["score"]

    selected = []

    for item in scores:

        if (
            top_score - item["score"]
            <= gap
        ):

            selected.append(item)

            if len(selected) >= max_concepts:
                break

    return selected


def select_relative_gap(
    scores,
    ratio,
    gap,
    max_concepts=MAX_CONCEPTS,
):

    if not scores:
        return []

    top_score = scores[0]["score"]

    selected = []

    relative_threshold = (
        top_score * ratio
    )

    for item in scores:

        relative_ok = (
            item["score"]
            >= relative_threshold
        )

        gap_ok = (
            top_score - item["score"]
            <= gap
        )

        if relative_ok and gap_ok:

            selected.append(item)

            if len(selected) >= max_concepts:
                break

    return selected


# ============================================================
# METRICS
# ============================================================

def evaluate_selection(
    records,
    score_records,
    strategy_name,
    selector,
):

    total_precision = 0.0
    total_recall = 0.0
    total_f1 = 0.0
    total_hit = 0.0

    reciprocal_ranks = []

    language_stats = defaultdict(
        lambda: {
            "records": 0,
            "correct": 0,
            "expected": 0,
        }
    )

    total_selected = 0
    zero_prediction_records = 0

    record_results = []

    for record, score_record in zip(
        records,
        score_records,
    ):

        expected = set(
            record["Expected_Concepts"]
        )

        selected = selector(
            score_record["all_concept_scores"]
        )

        predicted = {
            item["concept"]
            for item in selected
        }

        correct = (
            expected & predicted
        )

        precision = (
            len(correct) / len(predicted)
            if predicted
            else 0.0
        )

        recall = (
            len(correct) / len(expected)
            if expected
            else 0.0
        )

        if precision + recall > 0:

            f1 = (
                2
                * precision
                * recall
                / (precision + recall)
            )

        else:
            f1 = 0.0

        hit = (
            1.0
            if correct
            else 0.0
        )

        total_precision += precision
        total_recall += recall
        total_f1 += f1
        total_hit += hit

        total_selected += len(selected)

        if not selected:
            zero_prediction_records += 1

        reciprocal_rank = 0.0

        for rank, item in enumerate(
            selected,
            start=1,
        ):

            if item["concept"] in expected:

                reciprocal_rank = 1.0 / rank
                break

        reciprocal_ranks.append(
            reciprocal_rank
        )

        language = record.get(
            "Detected_Language",
            record.get("Language", "unknown"),
        )

        language_stats[language][
            "records"
        ] += 1

        language_stats[language][
            "correct"
        ] += len(correct)

        language_stats[language][
            "expected"
        ] += len(expected)

        record_results.append({
            "ID": record["ID"],
            "language": language,
            "expected": sorted(expected),
            "predicted": [
                item["concept"]
                for item in selected
            ],
            "scores": selected,
            "correct": sorted(correct),
            "missed": sorted(
                expected - predicted
            ),
            "false_positive": sorted(
                predicted - expected
            ),
        })

    n = len(records)

    language_recall = {}

    for language, stats in (
        language_stats.items()
    ):

        language_recall[language] = (
            stats["correct"]
            / stats["expected"]
            if stats["expected"]
            else 0.0
        )

    return {
        "strategy": strategy_name,
        "precision": total_precision / n,
        "recall": total_recall / n,
        "f1": total_f1 / n,
        "hit_rate": total_hit / n,
        "MRR": (
            sum(reciprocal_ranks) / n
        ),
        "language_recall": language_recall,
        "average_concepts_per_record": (
            total_selected / n
        ),
        "zero_prediction_records": (
            zero_prediction_records
        ),
        "records": record_results,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("E5 HYBRID ADAPTIVE CONCEPT SELECTION")
    print("=" * 75)

    print(
        f"\nEvaluation data: "
        f"{DATA_FILE}"
    )

    records = load_jsonl(
        DATA_FILE
    )

    taxonomy = load_taxonomy()

    print(
        f"Evaluation records : "
        f"{len(records)}"
    )

    print(
        f"Concept taxonomy   : "
        f"{len(taxonomy)}"
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("Loading Multilingual-E5...")
    print("=" * 75)

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device: {device}")

    model = SentenceTransformer(
        MODEL_NAME,
        device=device,
    )

    print("Model loaded.")

    # --------------------------------------------------------
    # Encode documents
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("Encoding documents...")
    print("=" * 75)

    texts = [
        record["Text"]
        for record in records
    ]

    document_embeddings = encode_documents(
        model,
        texts,
    )

    # --------------------------------------------------------
    # Encode concepts
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("Encoding concept representations...")
    print("=" * 75)

    (
        concept_names,
        description_embeddings,
        include_embeddings,
    ) = encode_concepts(
        model,
        taxonomy,
    )

    # --------------------------------------------------------
    # Calculate scores
    # --------------------------------------------------------

    print("\nCalculating all 20 concept scores...")

    (
        description_scores,
        include_scores,
        hybrid_scores,
    ) = calculate_scores(
        document_embeddings,
        description_embeddings,
        include_embeddings,
    )

    # --------------------------------------------------------
    # Save all scores
    # --------------------------------------------------------

    print("\nSaving all concept scores...")

    save_all_scores(
        records,
        concept_names,
        description_scores,
        include_scores,
        hybrid_scores,
    )

    print(
        f"Saved: {SCORES_FILE}"
    )

    # --------------------------------------------------------
    # Load saved score records
    # --------------------------------------------------------

    with open(
        SCORES_FILE,
        "r",
        encoding="utf-8",
    ) as f:

        score_data = json.load(f)

    score_records = score_data["records"]

    # --------------------------------------------------------
    # Selection strategies
    # --------------------------------------------------------

    strategies = []

    # Top-K
    for k in TOP_K_VALUES:

        strategies.append((
            f"Top-{k}",
            lambda scores, k=k:
                select_top_k(scores, k),
        ))

    # Relative
    for ratio in RELATIVE_THRESHOLDS:

        strategies.append((
            f"Relative-{ratio:.2f}",
            lambda scores, ratio=ratio:
                select_relative(
                    scores,
                    ratio,
                ),
        ))

    # Gap
    for gap in GAP_THRESHOLDS:

        strategies.append((
            f"Gap-{gap:.2f}",
            lambda scores, gap=gap:
                select_gap(
                    scores,
                    gap,
                ),
        ))

    # Relative + Gap
    hybrid_rules = [
        (0.90, 0.05),
        (0.85, 0.05),
        (0.80, 0.05),
        (0.75, 0.05),
        (0.85, 0.08),
        (0.80, 0.08),
        (0.75, 0.08),
    ]

    for ratio, gap in hybrid_rules:

        strategies.append((
            f"Relative-{ratio:.2f}_Gap-{gap:.2f}",
            lambda scores,
                   ratio=ratio,
                   gap=gap:
                select_relative_gap(
                    scores,
                    ratio,
                    gap,
                ),
        ))

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    results = []

    for strategy_name, selector in strategies:

        print("\n" + "=" * 75)
        print(
            f"STRATEGY: {strategy_name}"
        )
        print("=" * 75)

        result = evaluate_selection(
            records,
            score_records,
            strategy_name,
            selector,
        )

        results.append(result)

        print(
            f"Precision              : "
            f"{result['precision']:.4f}"
        )

        print(
            f"Recall                 : "
            f"{result['recall']:.4f}"
        )

        print(
            f"F1                     : "
            f"{result['f1']:.4f}"
        )

        print(
            f"Hit Rate               : "
            f"{result['hit_rate']:.4f}"
        )

        print(
            f"MRR                    : "
            f"{result['MRR']:.4f}"
        )

        print(
            f"Avg concepts/record    : "
            f"{result['average_concepts_per_record']:.2f}"
        )

        print(
            f"Zero prediction records: "
            f"{result['zero_prediction_records']}"
        )

        print(
            "Language Recall:"
        )

        for language, recall in sorted(
            result["language_recall"].items()
        ):

            print(
                f"  {language}: "
                f"{recall:.4f}"
            )

    # --------------------------------------------------------
    # Sort by F1
    # --------------------------------------------------------

    ranked = sorted(
        results,
        key=lambda x: x["f1"],
        reverse=True,
    )

    print("\n" + "=" * 75)
    print("FINAL STRATEGY COMPARISON")
    print("=" * 75)

    print(
        f"{'Strategy':35s}"
        f"{'P':>8}"
        f"{'R':>8}"
        f"{'F1':>8}"
        f"{'MRR':>8}"
        f"{'AvgN':>8}"
    )

    print("-" * 75)

    for result in ranked:

        print(
            f"{result['strategy']:35s}"
            f"{result['precision']:8.4f}"
            f"{result['recall']:8.4f}"
            f"{result['f1']:8.4f}"
            f"{result['MRR']:8.4f}"
            f"{result['average_concepts_per_record']:8.2f}"
        )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    output = {
        "model": MODEL_NAME,
        "description_weight": DESCRIPTION_WEIGHT,
        "include_weight": INCLUDE_WEIGHT,
        "max_concepts": MAX_CONCEPTS,
        "evaluation_records": len(records),
        "strategies": results,
        "ranking_by_f1": [
            {
                "strategy": result["strategy"],
                "precision": result["precision"],
                "recall": result["recall"],
                "f1": result["f1"],
                "MRR": result["MRR"],
                "average_concepts_per_record": (
                    result[
                        "average_concepts_per_record"
                    ]
                ),
            }
            for result in ranked
        ],
    }

    with open(
        RESULTS_FILE,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            output,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n" + "=" * 75)
    print("EVALUATION COMPLETED")
    print("=" * 75)

    print(
        f"All scores saved to:\n"
        f"{SCORES_FILE}"
    )

    print(
        f"\nSelection results saved to:\n"
        f"{RESULTS_FILE}"
    )


if __name__ == "__main__":
    main()