import json
from collections import Counter
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# Configuration
# ============================================================

DATA_FILE = Path(
    "data/final/concept_evaluation_annotated.jsonl"
)

MODELS = {
    "Multilingual-E5": {
        "path": "intfloat/multilingual-e5-base",
        "strategy": "Top-2",
    },
    "Multilingual-MPNet": {
        "path":
            "sentence-transformers/"
            "paraphrase-multilingual-mpnet-base-v2",
        "strategy": "Relative-0.75",
    },
}

CHUNK_SIZE = 1800
CHUNK_OVERLAP = 200

MAX_CONCEPTS = 4
RELATIVE_RATIO = 0.75

OUTPUT_DIR = Path(
    "data/final/concept_model_evaluation"
)

OUTPUT_FILE = (
    OUTPUT_DIR /
    "strategy_record_comparison.json"
)


# ============================================================
# Data
# ============================================================

def load_records():

    records = []

    with DATA_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            line = line.strip()

            if line:
                records.append(
                    json.loads(line)
                )

    if len(records) != 60:

        raise ValueError(
            f"Expected 60 records, "
            f"found {len(records)}"
        )

    return records


# ============================================================
# Taxonomy
# ============================================================

def load_taxonomy():

    taxonomy_file = Path(
        "tests/nlp/concept_taxonomy.py"
    )

    # Import directly so that the exact same taxonomy
    # used by the previous experiments is used here.
    import sys

    sys.path.insert(
        0,
        str(taxonomy_file.parent.resolve())
    )

    from concept_taxonomy import (
        CONCEPT_TAXONOMY
    )

    names = [
        concept["name"]
        for concept in CONCEPT_TAXONOMY.values()
    ]

    descriptions = [
        concept["description"]
        for concept in CONCEPT_TAXONOMY.values()
    ]

    return names, descriptions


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

        chunks.append(
            text[start:end]
        )

        if end == len(text):
            break

        start = (
            end -
            CHUNK_OVERLAP
        )

    return chunks


# ============================================================
# Embeddings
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

    embedding = np.mean(
        embeddings,
        axis=0
    )

    norm = np.linalg.norm(
        embedding
    )

    if norm > 0:
        embedding = (
            embedding /
            norm
        )

    return embedding


def encode_concepts(
    model,
    descriptions,
    model_name
):

    texts = descriptions

    if model_name == "Multilingual-E5":

        texts = [
            f"passage: {text}"
            for text in texts
        ]

    return model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


# ============================================================
# Selection Strategies
# ============================================================

def select_top_k(
    ranked_indices,
    k
):

    return list(
        ranked_indices[:k]
    )


def select_relative_075(
    ranked_indices,
    scores
):

    if len(ranked_indices) == 0:
        return []

    top_score = scores[
        ranked_indices[0]
    ]

    selected = []

    for index in ranked_indices:

        score = scores[index]

        if (
            score >=
            top_score * RELATIVE_RATIO
        ):

            selected.append(
                index
            )

        if len(selected) >= MAX_CONCEPTS:
            break

    return selected


# ============================================================
# Record Analysis
# ============================================================

def analyze_prediction(
    expected,
    predicted
):

    expected = set(expected)
    predicted = set(predicted)

    correct = (
        expected &
        predicted
    )

    missed = (
        expected -
        predicted
    )

    false_positives = (
        predicted -
        expected
    )

    return {
        "correct": sorted(correct),
        "missed": sorted(missed),
        "false_positives":
            sorted(false_positives),
    }


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 72)
    print(
        "E5 TOP-2 vs MPNet RELATIVE-0.75"
    )
    print("RECORD-LEVEL CONCEPT COMPARISON")
    print("=" * 72)

    records = load_records()

    concept_names, concept_descriptions = (
        load_taxonomy()
    )

    print(
        f"\nLoaded records : {len(records)}"
    )

    print(
        f"Concepts       : {len(concept_names)}"
    )

    all_predictions = {}

    # ========================================================
    # Generate predictions
    # ========================================================

    for model_name, config in (
        MODELS.items()
    ):

        print("\n" + "=" * 72)

        print(
            f"MODEL: {model_name}"
        )

        print(
            f"Strategy: {config['strategy']}"
        )

        print("=" * 72)

        model = SentenceTransformer(
            config["path"]
        )

        print(
            "Model loaded."
        )

        print(
            "\nEncoding concepts..."
        )

        concept_embeddings = (
            encode_concepts(
                model,
                concept_descriptions,
                model_name
            )
        )

        print(
            "Encoding documents..."
        )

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
            "\nCalculating similarity..."
        )

        similarity_matrix = (
            cosine_similarity(
                document_embeddings,
                concept_embeddings
            )
        )

        predictions = {}

        for i, record in enumerate(
            records
        ):

            scores = (
                similarity_matrix[i]
            )

            ranked_indices = (
                np.argsort(scores)[::-1]
            )

            if config["strategy"] == "Top-2":

                selected_indices = (
                    select_top_k(
                        ranked_indices,
                        2
                    )
                )

            elif (
                config["strategy"]
                == "Relative-0.75"
            ):

                selected_indices = (
                    select_relative_075(
                        ranked_indices,
                        scores
                    )
                )

            else:

                raise ValueError(
                    "Unknown strategy"
                )

            predictions[
                record["ID"]
            ] = {
                "concepts": [
                    concept_names[index]
                    for index in selected_indices
                ],
                "scores": {
                    concept_names[index]:
                        round(
                            float(
                                scores[index]
                            ),
                            6
                        )
                    for index in selected_indices
                },
            }

        all_predictions[
            model_name
        ] = predictions

        del model

        print(
            f"\nGenerated predictions: "
            f"{len(predictions)}"
        )


    # ========================================================
    # Record-level comparison
    # ========================================================

    print("\n" + "=" * 72)
    print(
        "RECORD-LEVEL COMPARISON"
    )
    print("=" * 72)

    comparison_records = []

    e5_only_correct = Counter()
    mpnet_only_correct = Counter()

    common_correct = Counter()

    e5_only_missed = Counter()
    mpnet_only_missed = Counter()

    common_missed = Counter()

    e5_only_fp = Counter()
    mpnet_only_fp = Counter()

    common_fp = Counter()

    language_summary = {
        "en": {
            "records": 0,
            "e5_correct": 0,
            "mpnet_correct": 0,
            "e5_missed": 0,
            "mpnet_missed": 0,
        },
        "hi": {
            "records": 0,
            "e5_correct": 0,
            "mpnet_correct": 0,
            "e5_missed": 0,
            "mpnet_missed": 0,
        },
        "mr": {
            "records": 0,
            "e5_correct": 0,
            "mpnet_correct": 0,
            "e5_missed": 0,
            "mpnet_missed": 0,
        },
    }

    e5_better_records = 0
    mpnet_better_records = 0
    tied_records = 0

    for record in records:

        record_id = record["ID"]

        expected = record[
            "Expected_Concepts"
        ]

        e5_prediction = (
            all_predictions[
                "Multilingual-E5"
            ][record_id]
        )

        mpnet_prediction = (
            all_predictions[
                "Multilingual-MPNet"
            ][record_id]
        )

        e5_analysis = (
            analyze_prediction(
                expected,
                e5_prediction[
                    "concepts"
                ]
            )
        )

        mpnet_analysis = (
            analyze_prediction(
                expected,
                mpnet_prediction[
                    "concepts"
                ]
            )
        )

        e5_correct = set(
            e5_analysis["correct"]
        )

        mpnet_correct = set(
            mpnet_analysis["correct"]
        )

        e5_missed = set(
            e5_analysis["missed"]
        )

        mpnet_missed = set(
            mpnet_analysis["missed"]
        )

        e5_fp = set(
            e5_analysis[
                "false_positives"
            ]
        )

        mpnet_fp = set(
            mpnet_analysis[
                "false_positives"
            ]
        )

        only_e5_correct = (
            e5_correct -
            mpnet_correct
        )

        only_mpnet_correct = (
            mpnet_correct -
            e5_correct
        )

        both_correct = (
            e5_correct &
            mpnet_correct
        )

        only_e5_missed = (
            e5_missed -
            mpnet_missed
        )

        only_mpnet_missed = (
            mpnet_missed -
            e5_missed
        )

        both_missed = (
            e5_missed &
            mpnet_missed
        )

        only_e5_fp = (
            e5_fp -
            mpnet_fp
        )

        only_mpnet_fp = (
            mpnet_fp -
            e5_fp
        )

        both_fp = (
            e5_fp &
            mpnet_fp
        )

        e5_score = len(
            e5_correct
        )

        mpnet_score = len(
            mpnet_correct
        )

        if e5_score > mpnet_score:

            winner = "E5"
            e5_better_records += 1

        elif mpnet_score > e5_score:

            winner = "MPNet"
            mpnet_better_records += 1

        else:

            winner = "Tie"
            tied_records += 1

        # ----------------------------------------------------
        # Counters
        # ----------------------------------------------------

        e5_only_correct.update(
            only_e5_correct
        )

        mpnet_only_correct.update(
            only_mpnet_correct
        )

        common_correct.update(
            both_correct
        )

        e5_only_missed.update(
            only_e5_missed
        )

        mpnet_only_missed.update(
            only_mpnet_missed
        )

        common_missed.update(
            both_missed
        )

        e5_only_fp.update(
            only_e5_fp
        )

        mpnet_only_fp.update(
            only_mpnet_fp
        )

        common_fp.update(
            both_fp
        )

        # ----------------------------------------------------
        # Language
        # ----------------------------------------------------

        language = record[
            "Language"
        ]

        if language in language_summary:

            language_summary[
                language
            ]["records"] += 1

            language_summary[
                language
            ]["e5_correct"] += len(
                e5_correct
            )

            language_summary[
                language
            ]["mpnet_correct"] += len(
                mpnet_correct
            )

            language_summary[
                language
            ]["e5_missed"] += len(
                e5_missed
            )

            language_summary[
                language
            ]["mpnet_missed"] += len(
                mpnet_missed
            )

        # ----------------------------------------------------
        # Save record comparison
        # ----------------------------------------------------

        comparison_records.append({

            "ID": record_id,

            "language": language,

            "title": record.get(
                "Title",
                ""
            ),

            "expected": sorted(
                expected
            ),

            "E5": {
                "strategy":
                    "Top-2",
                "predicted":
                    e5_prediction[
                        "concepts"
                    ],
                "scores":
                    e5_prediction[
                        "scores"
                    ],
                "correct":
                    sorted(e5_correct),
                "missed":
                    sorted(e5_missed),
                "false_positives":
                    sorted(e5_fp),
            },

            "MPNet": {
                "strategy":
                    "Relative-0.75",
                "predicted":
                    mpnet_prediction[
                        "concepts"
                    ],
                "scores":
                    mpnet_prediction[
                        "scores"
                    ],
                "correct":
                    sorted(mpnet_correct),
                "missed":
                    sorted(mpnet_missed),
                "false_positives":
                    sorted(mpnet_fp),
            },

            "comparison": {

                "E5_only_correct":
                    sorted(
                        only_e5_correct
                    ),

                "MPNet_only_correct":
                    sorted(
                        only_mpnet_correct
                    ),

                "common_correct":
                    sorted(
                        both_correct
                    ),

                "E5_only_missed":
                    sorted(
                        only_e5_missed
                    ),

                "MPNet_only_missed":
                    sorted(
                        only_mpnet_missed
                    ),

                "common_missed":
                    sorted(
                        both_missed
                    ),

                "E5_only_false_positives":
                    sorted(
                        only_e5_fp
                    ),

                "MPNet_only_false_positives":
                    sorted(
                        only_mpnet_fp
                    ),

                "common_false_positives":
                    sorted(
                        both_fp
                    ),

                "record_winner":
                    winner,
            },
        })


    # ========================================================
    # Print summary
    # ========================================================

    print("\n" + "-" * 72)
    print(
        "RECORD-LEVEL SUMMARY"
    )
    print("-" * 72)

    print(
        f"E5 better records    : "
        f"{e5_better_records}"
    )

    print(
        f"MPNet better records : "
        f"{mpnet_better_records}"
    )

    print(
        f"Tied records         : "
        f"{tied_records}"
    )

    print("\n" + "-" * 72)
    print(
        "E5-ONLY CORRECT CONCEPTS"
    )
    print("-" * 72)

    for concept, count in (
        e5_only_correct.most_common()
    ):

        print(
            f"  {concept}: {count}"
        )

    print("\n" + "-" * 72)
    print(
        "MPNET-ONLY CORRECT CONCEPTS"
    )
    print("-" * 72)

    for concept, count in (
        mpnet_only_correct.most_common()
    ):

        print(
            f"  {concept}: {count}"
        )

    print("\n" + "-" * 72)
    print(
        "COMMON CORRECT CONCEPTS"
    )
    print("-" * 72)

    for concept, count in (
        common_correct.most_common()
    ):

        print(
            f"  {concept}: {count}"
        )

    print("\n" + "-" * 72)
    print(
        "E5-ONLY MISSED CONCEPTS"
    )
    print("-" * 72)

    for concept, count in (
        e5_only_missed.most_common()
    ):

        print(
            f"  {concept}: {count}"
        )

    print("\n" + "-" * 72)
    print(
        "MPNET-ONLY MISSED CONCEPTS"
    )
    print("-" * 72)

    for concept, count in (
        mpnet_only_missed.most_common()
    ):

        print(
            f"  {concept}: {count}"
        )

    print("\n" + "-" * 72)
    print(
        "COMMON MISSED CONCEPTS"
    )
    print("-" * 72)

    for concept, count in (
        common_missed.most_common()
    ):

        print(
            f"  {concept}: {count}"
        )

    print("\n" + "-" * 72)
    print(
        "E5-ONLY FALSE POSITIVES"
    )
    print("-" * 72)

    for concept, count in (
        e5_only_fp.most_common()
    ):

        print(
            f"  {concept}: {count}"
        )

    print("\n" + "-" * 72)
    print(
        "MPNET-ONLY FALSE POSITIVES"
    )
    print("-" * 72)

    for concept, count in (
        mpnet_only_fp.most_common()
    ):

        print(
            f"  {concept}: {count}"
        )

    print("\n" + "-" * 72)
    print(
        "COMMON FALSE POSITIVES"
    )
    print("-" * 72)

    for concept, count in (
        common_fp.most_common()
    ):

        print(
            f"  {concept}: {count}"
        )

    # ========================================================
    # Language summary
    # ========================================================

    print("\n" + "-" * 72)
    print(
        "LANGUAGE-WISE COMPARISON"
    )
    print("-" * 72)

    for language, data in (
        language_summary.items()
    ):

        print(
            f"\n{language.upper()}"
        )

        print(
            f"  Records       : "
            f"{data['records']}"
        )

        print(
            f"  E5 correct    : "
            f"{data['e5_correct']}"
        )

        print(
            f"  MPNet correct : "
            f"{data['mpnet_correct']}"
        )

        print(
            f"  E5 missed     : "
            f"{data['e5_missed']}"
        )

        print(
            f"  MPNet missed  : "
            f"{data['mpnet_missed']}"
        )

    # ========================================================
    # Save
    # ========================================================

    output = {

        "evaluation": {
            "records": len(records),
            "E5_strategy":
                "Top-2",
            "MPNet_strategy":
                "Relative-0.75",
            "chunk_size":
                CHUNK_SIZE,
            "chunk_overlap":
                CHUNK_OVERLAP,
        },

        "record_summary": {
            "E5_better_records":
                e5_better_records,
            "MPNet_better_records":
                mpnet_better_records,
            "tied_records":
                tied_records,
        },

        "concept_summary": {

            "E5_only_correct":
                dict(
                    e5_only_correct
                ),

            "MPNet_only_correct":
                dict(
                    mpnet_only_correct
                ),

            "common_correct":
                dict(
                    common_correct
                ),

            "E5_only_missed":
                dict(
                    e5_only_missed
                ),

            "MPNet_only_missed":
                dict(
                    mpnet_only_missed
                ),

            "common_missed":
                dict(
                    common_missed
                ),

            "E5_only_false_positives":
                dict(
                    e5_only_fp
                ),

            "MPNet_only_false_positives":
                dict(
                    mpnet_only_fp
                ),

            "common_false_positives":
                dict(
                    common_fp
                ),
        },

        "language_summary":
            language_summary,

        "records":
            comparison_records,
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            ensure_ascii=False,
            indent=2
        )

    print(
        "\n" + "=" * 72
    )

    print(
        "COMPARISON COMPLETE"
    )

    print(
        f"Saved: {OUTPUT_FILE}"
    )

    print(
        "=" * 72
    )


if __name__ == "__main__":
    main()