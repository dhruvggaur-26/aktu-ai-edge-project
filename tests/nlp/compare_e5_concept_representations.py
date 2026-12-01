"""
E5 Concept Representation Comparison
=====================================

Compares already-generated E5 evaluation results:

1. Description
2. Description + Include

No embedding model is loaded.
No new inference is performed.

The comparison is performed directly from the saved
record-level evaluation JSON files.
"""

import json
from collections import Counter
from pathlib import Path


# ============================================================
# Paths
# ============================================================

DESCRIPTION_FILE = Path(
    "data/final/concept_rich_evaluation/"
    "description_multilingual_e5.json"
)

INCLUDE_FILE = Path(
    "data/final/concept_rich_evaluation/"
    "description_include_multilingual_e5.json"
)

OUTPUT_FILE = Path(
    "data/final/concept_rich_evaluation/"
    "e5_representation_comparison.json"
)


# ============================================================
# Load JSON
# ============================================================

def load_json(path):

    if not path.exists():

        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ============================================================
# Convert record list to dictionary
# ============================================================

def index_records(data):

    records = data.get(
        "records",
        []
    )

    if not records:

        raise ValueError(
            "No records found in evaluation JSON."
        )

    return {
        record["ID"]: record
        for record in records
    }


# ============================================================
# Set helpers
# ============================================================

def get_correct(record):

    return set(
        record.get("metrics", {})
        .get("@3", {})
        .keys()
    )


def get_prediction_names(record):

    return [
        item["concept"]
        for item in record.get(
            "top_predictions",
            []
        )[:3]
    ]


def get_correct_concepts(
    record
):

    expected = set(
        record.get(
            "expected_concepts",
            []
        )
    )

    predicted = set(
        get_prediction_names(record)
    )

    return expected & predicted


def get_missed_concepts(
    record
):

    expected = set(
        record.get(
            "expected_concepts",
            []
        )
    )

    predicted = set(
        get_prediction_names(record)
    )

    return expected - predicted


def get_false_positives(
    record
):

    expected = set(
        record.get(
            "expected_concepts",
            []
        )
    )

    predicted = set(
        get_prediction_names(record)
    )

    return predicted - expected


# ============================================================
# Main comparison
# ============================================================

def main():

    print("=" * 75)
    print(
        "E5 DESCRIPTION vs DESCRIPTION+INCLUDE"
    )
    print(
        "RECORD-LEVEL CONCEPT COMPARISON"
    )
    print("=" * 75)

    description_data = load_json(
        DESCRIPTION_FILE
    )

    include_data = load_json(
        INCLUDE_FILE
    )

    description_records = index_records(
        description_data
    )

    include_records = index_records(
        include_data
    )

    print(
        f"\nDescription records : "
        f"{len(description_records)}"
    )

    print(
        f"Include records     : "
        f"{len(include_records)}"
    )

    # --------------------------------------------------------
    # Validate same evaluation set
    # --------------------------------------------------------

    description_ids = set(
        description_records.keys()
    )

    include_ids = set(
        include_records.keys()
    )

    if description_ids != include_ids:

        missing_in_include = (
            description_ids -
            include_ids
        )

        missing_in_description = (
            include_ids -
            description_ids
        )

        raise ValueError(
            "Evaluation record IDs do not match.\n"
            f"Missing in Include: "
            f"{sorted(missing_in_include)}\n"
            f"Missing in Description: "
            f"{sorted(missing_in_description)}"
        )

    print(
        "\nRecord ID validation: PASSED"
    )

    # ========================================================
    # Counters
    # ========================================================

    include_only_correct = Counter()
    description_only_correct = Counter()
    common_correct = Counter()

    include_only_missed = Counter()
    description_only_missed = Counter()
    common_missed = Counter()

    include_only_fp = Counter()
    description_only_fp = Counter()
    common_fp = Counter()

    # Important concepts identified in previous analysis
    focus_concepts = [
        "Tribal Development",
        "Culture & Heritage",
        "Social Welfare & Inclusion",
        "Education",
        "Economy & Finance",
        "Governance & Public Administration",
        "Defence & Security",
        "International Relations & Diplomacy",
    ]

    focus_stats = {
        concept: {
            "description_correct": 0,
            "include_correct": 0,
            "description_missed": 0,
            "include_missed": 0,
            "description_false_positive": 0,
            "include_false_positive": 0,
        }
        for concept in focus_concepts
    }

    # ========================================================
    # Record-level comparison
    # ========================================================

    comparison_records = []

    description_better_records = 0
    include_better_records = 0
    tied_records = 0

    for record_id in sorted(
        description_ids
    ):

        description_record = (
            description_records[
                record_id
            ]
        )

        include_record = (
            include_records[
                record_id
            ]
        )

        # ----------------------------------------------------
        # Validate language / expected concepts
        # ----------------------------------------------------

        if (
            description_record.get(
                "language"
            )
            != include_record.get(
                "language"
            )
        ):

            raise ValueError(
                f"Language mismatch for {record_id}"
            )

        description_expected = set(
            description_record.get(
                "expected_concepts",
                []
            )
        )

        include_expected = set(
            include_record.get(
                "expected_concepts",
                []
            )
        )

        if (
            description_expected
            != include_expected
        ):

            raise ValueError(
                f"Expected concept mismatch "
                f"for {record_id}"
            )

        expected = description_expected

        # ----------------------------------------------------
        # Predictions
        # ----------------------------------------------------

        description_predicted = set(
            get_prediction_names(
                description_record
            )
        )

        include_predicted = set(
            get_prediction_names(
                include_record
            )
        )

        # ----------------------------------------------------
        # Correct / missed / false positives
        # ----------------------------------------------------

        description_correct = (
            expected &
            description_predicted
        )

        include_correct = (
            expected &
            include_predicted
        )

        description_missed = (
            expected -
            description_predicted
        )

        include_missed = (
            expected -
            include_predicted
        )

        description_fp = (
            description_predicted -
            expected
        )

        include_fp = (
            include_predicted -
            expected
        )

        # ----------------------------------------------------
        # Differences
        # ----------------------------------------------------

        include_only_correct_record = (
            include_correct -
            description_correct
        )

        description_only_correct_record = (
            description_correct -
            include_correct
        )

        common_correct_record = (
            include_correct &
            description_correct
        )

        include_only_missed_record = (
            include_missed -
            description_missed
        )

        description_only_missed_record = (
            description_missed -
            include_missed
        )

        common_missed_record = (
            include_missed &
            description_missed
        )

        include_only_fp_record = (
            include_fp -
            description_fp
        )

        description_only_fp_record = (
            description_fp -
            include_fp
        )

        common_fp_record = (
            include_fp &
            description_fp
        )

        # ----------------------------------------------------
        # Record score
        # ----------------------------------------------------

        description_score = len(
            description_correct
        )

        include_score = len(
            include_correct
        )

        if include_score > description_score:

            record_winner = "Include"

            include_better_records += 1

        elif description_score > include_score:

            record_winner = "Description"

            description_better_records += 1

        else:

            record_winner = "Tie"

            tied_records += 1

        # ----------------------------------------------------
        # Update counters
        # ----------------------------------------------------

        include_only_correct.update(
            include_only_correct_record
        )

        description_only_correct.update(
            description_only_correct_record
        )

        common_correct.update(
            common_correct_record
        )

        include_only_missed.update(
            include_only_missed_record
        )

        description_only_missed.update(
            description_only_missed_record
        )

        common_missed.update(
            common_missed_record
        )

        include_only_fp.update(
            include_only_fp_record
        )

        description_only_fp.update(
            description_only_fp_record
        )

        common_fp.update(
            common_fp_record
        )

        # ----------------------------------------------------
        # Focus concept analysis
        # ----------------------------------------------------

        for concept in focus_concepts:

            if concept in description_correct:

                focus_stats[
                    concept
                ]["description_correct"] += 1

            if concept in include_correct:

                focus_stats[
                    concept
                ]["include_correct"] += 1

            if concept in description_missed:

                focus_stats[
                    concept
                ]["description_missed"] += 1

            if concept in include_missed:

                focus_stats[
                    concept
                ]["include_missed"] += 1

            if concept in description_fp:

                focus_stats[
                    concept
                ]["description_false_positive"] += 1

            if concept in include_fp:

                focus_stats[
                    concept
                ]["include_false_positive"] += 1

        # ----------------------------------------------------
        # Save record comparison
        # ----------------------------------------------------

        comparison_records.append({

            "ID": record_id,

            "language":
                description_record[
                    "language"
                ],

            "title":
                description_record.get(
                    "title",
                    ""
                ),

            "expected":
                sorted(expected),

            "Description": {

                "predicted":
                    sorted(
                        description_predicted
                    ),

                "correct":
                    sorted(
                        description_correct
                    ),

                "missed":
                    sorted(
                        description_missed
                    ),

                "false_positives":
                    sorted(
                        description_fp
                    ),
            },

            "Description+Include": {

                "predicted":
                    sorted(
                        include_predicted
                    ),

                "correct":
                    sorted(
                        include_correct
                    ),

                "missed":
                    sorted(
                        include_missed
                    ),

                "false_positives":
                    sorted(
                        include_fp
                    ),
            },

            "comparison": {

                "include_only_correct":
                    sorted(
                        include_only_correct_record
                    ),

                "description_only_correct":
                    sorted(
                        description_only_correct_record
                    ),

                "common_correct":
                    sorted(
                        common_correct_record
                    ),

                "include_only_missed":
                    sorted(
                        include_only_missed_record
                    ),

                "description_only_missed":
                    sorted(
                        description_only_missed_record
                    ),

                "common_missed":
                    sorted(
                        common_missed_record
                    ),

                "include_only_false_positives":
                    sorted(
                        include_only_fp_record
                    ),

                "description_only_false_positives":
                    sorted(
                        description_only_fp_record
                    ),

                "common_false_positives":
                    sorted(
                        common_fp_record
                    ),

                "record_winner":
                    record_winner,
            },
        })

    # ========================================================
    # Print record summary
    # ========================================================

    print("\n" + "=" * 75)
    print(
        "RECORD-LEVEL SUMMARY"
    )
    print("=" * 75)

    print(
        f"\nDescription better : "
        f"{description_better_records}"
    )

    print(
        f"Include better     : "
        f"{include_better_records}"
    )

    print(
        f"Tied               : "
        f"{tied_records}"
    )

    # ========================================================
    # Print concept-level changes
    # ========================================================

    print("\n" + "-" * 75)
    print(
        "INCLUDE-ONLY CORRECT CONCEPTS"
    )
    print("-" * 75)

    if include_only_correct:

        for concept, count in (
            include_only_correct.most_common()
        ):

            print(
                f"  {concept}: {count}"
            )

    else:

        print("  None")

    print("\n" + "-" * 75)
    print(
        "DESCRIPTION-ONLY CORRECT CONCEPTS"
    )
    print("-" * 75)

    if description_only_correct:

        for concept, count in (
            description_only_correct.most_common()
        ):

            print(
                f"  {concept}: {count}"
            )

    else:

        print("  None")

    print("\n" + "-" * 75)
    print(
        "COMMON CORRECT CONCEPTS"
    )
    print("-" * 75)

    for concept, count in (
        common_correct.most_common()
    ):

        print(
            f"  {concept}: {count}"
        )

    # ========================================================
    # Missed concepts
    # ========================================================

    print("\n" + "-" * 75)
    print(
        "INCLUDE-ONLY FIXED MISSES"
    )
    print("-" * 75)

    if include_only_missed:

        for concept, count in (
            include_only_missed.most_common()
        ):

            print(
                f"  {concept}: {count}"
            )

    else:

        print("  None")

    print("\n" + "-" * 75)
    print(
        "DESCRIPTION-ONLY FIXED MISSES"
    )
    print("-" * 75)

    if description_only_missed:

        for concept, count in (
            description_only_missed.most_common()
        ):

            print(
                f"  {concept}: {count}"
            )

    else:

        print("  None")

    print("\n" + "-" * 75)
    print(
        "COMMON MISSED CONCEPTS"
    )
    print("-" * 75)

    for concept, count in (
        common_missed.most_common()
    ):

        print(
            f"  {concept}: {count}"
        )

    # ========================================================
    # False positives
    # ========================================================

    print("\n" + "-" * 75)
    print(
        "INCLUDE-ONLY FALSE POSITIVES"
    )
    print("-" * 75)

    if include_only_fp:

        for concept, count in (
            include_only_fp.most_common()
        ):

            print(
                f"  {concept}: {count}"
            )

    else:

        print("  None")

    print("\n" + "-" * 75)
    print(
        "DESCRIPTION-ONLY FALSE POSITIVES"
    )
    print("-" * 75)

    if description_only_fp:

        for concept, count in (
            description_only_fp.most_common()
        ):

            print(
                f"  {concept}: {count}"
            )

    else:

        print("  None")

    print("\n" + "-" * 75)
    print(
        "COMMON FALSE POSITIVES"
    )
    print("-" * 75)

    for concept, count in (
        common_fp.most_common()
    ):

        print(
            f"  {concept}: {count}"
        )

    # ========================================================
    # Focus concepts
    # ========================================================

    print("\n" + "=" * 75)
    print(
        "FOCUS CONCEPT ANALYSIS"
    )
    print("=" * 75)

    print(
        "\n"
        "Concept                                      "
        "Desc Correct  Include Correct  "
        "Desc Miss  Include Miss  "
        "Desc FP  Include FP"
    )

    print("-" * 75)

    for concept in focus_concepts:

        stats = focus_stats[
            concept
        ]

        print(
            f"{concept:<45}"
            f"{stats['description_correct']:>8}"
            f"{stats['include_correct']:>17}"
            f"{stats['description_missed']:>11}"
            f"{stats['include_missed']:>14}"
            f"{stats['description_false_positive']:>9}"
            f"{stats['include_false_positive']:>12}"
        )

    # ========================================================
    # Language analysis
    # ========================================================

    language_stats = {}

    for item in comparison_records:

        language = item[
            "language"
        ]

        if language not in language_stats:

            language_stats[
                language
            ] = {
                "records": 0,
                "description_correct": 0,
                "include_correct": 0,
                "description_missed": 0,
                "include_missed": 0,
            }

        stats = language_stats[
            language
        ]

        stats["records"] += 1

        stats[
            "description_correct"
        ] += len(
            item[
                "Description"
            ]["correct"]
        )

        stats[
            "include_correct"
        ] += len(
            item[
                "Description+Include"
            ]["correct"]
        )

        stats[
            "description_missed"
        ] += len(
            item[
                "Description"
            ]["missed"]
        )

        stats[
            "include_missed"
        ] += len(
            item[
                "Description+Include"
            ]["missed"]
        )

    print("\n" + "=" * 75)
    print(
        "LANGUAGE-WISE COMPARISON"
    )
    print("=" * 75)

    for language, stats in sorted(
        language_stats.items()
    ):

        print(
            f"\n{language.upper()}"
        )

        print(
            f"  Records              : "
            f"{stats['records']}"
        )

        print(
            f"  Description correct  : "
            f"{stats['description_correct']}"
        )

        print(
            f"  Include correct      : "
            f"{stats['include_correct']}"
        )

        print(
            f"  Description missed   : "
            f"{stats['description_missed']}"
        )

        print(
            f"  Include missed       : "
            f"{stats['include_missed']}"
        )

    # ========================================================
    # Save output
    # ========================================================

    output = {

        "evaluation": {

            "description_file":
                str(
                    DESCRIPTION_FILE
                ),

            "include_file":
                str(
                    INCLUDE_FILE
                ),

            "records":
                len(
                    comparison_records
                ),

            "comparison":
                "E5 Description vs "
                "E5 Description+Include",
        },

        "record_summary": {

            "description_better":
                description_better_records,

            "include_better":
                include_better_records,

            "tied":
                tied_records,
        },

        "concept_summary": {

            "include_only_correct":
                dict(
                    include_only_correct
                ),

            "description_only_correct":
                dict(
                    description_only_correct
                ),

            "common_correct":
                dict(
                    common_correct
                ),

            "include_only_missed":
                dict(
                    include_only_missed
                ),

            "description_only_missed":
                dict(
                    description_only_missed
                ),

            "common_missed":
                dict(
                    common_missed
                ),

            "include_only_false_positives":
                dict(
                    include_only_fp
                ),

            "description_only_false_positives":
                dict(
                    description_only_fp
                ),

            "common_false_positives":
                dict(
                    common_fp
                ),
        },

        "focus_concepts":
            focus_stats,

        "language_summary":
            language_stats,

        "records":
            comparison_records,
    }

    OUTPUT_FILE.parent.mkdir(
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

    print("\n" + "=" * 75)
    print(
        "COMPARISON COMPLETE"
    )
    print("=" * 75)

    print(
        f"Saved: {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()