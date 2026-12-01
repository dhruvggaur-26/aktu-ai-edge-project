import json
from pathlib import Path
from collections import Counter, defaultdict


BASE_DIR = Path(__file__).resolve().parents[2]

SCORES_FILE = (
    BASE_DIR
    / "data"
    / "final"
    / "concept_rich_evaluation"
    / "e5_hybrid_all_scores.json"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "final"
    / "concept_rich_evaluation"
    / "e5_top2_record_analysis.json"
)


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


def load_data():

    with open(
        SCORES_FILE,
        "r",
        encoding="utf-8",
    ) as f:
        return json.load(f)


def evaluate_record(record):

    expected = set(
        record["expected_concepts"]
    )

    predictions = record[
        "all_concept_scores"
    ][:2]

    predicted = {
        item["concept"]
        for item in predictions
    }

    correct = expected & predicted
    missed = expected - predicted
    false_positive = predicted - expected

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

    return {
        "ID": record["ID"],
        "language": record["language"],
        "expected": sorted(expected),
        "predicted": [
            item["concept"]
            for item in predictions
        ],
        "scores": predictions,
        "correct": sorted(correct),
        "missed": sorted(missed),
        "false_positive": sorted(false_positive),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main():

    print("=" * 75)
    print("E5 TOP-2 RECORD-LEVEL ANALYSIS")
    print("=" * 75)

    data = load_data()

    records = data["records"]

    print(
        f"\nTotal records: {len(records)}"
    )

    results = [
        evaluate_record(record)
        for record in records
    ]

    # ========================================================
    # Overall summary
    # ========================================================

    total_precision = sum(
        r["precision"]
        for r in results
    )

    total_recall = sum(
        r["recall"]
        for r in results
    )

    total_f1 = sum(
        r["f1"]
        for r in results
    )

    print("\n" + "=" * 75)
    print("OVERALL TOP-2 PERFORMANCE")
    print("=" * 75)

    print(
        f"Precision : "
        f"{total_precision / len(results):.4f}"
    )

    print(
        f"Recall    : "
        f"{total_recall / len(results):.4f}"
    )

    print(
        f"F1        : "
        f"{total_f1 / len(results):.4f}"
    )

    # ========================================================
    # Language analysis
    # ========================================================

    print("\n" + "=" * 75)
    print("LANGUAGE-LEVEL ANALYSIS")
    print("=" * 75)

    language_groups = defaultdict(list)

    for result in results:
        language_groups[
            result["language"]
        ].append(result)

    language_summary = {}

    for language, group in sorted(
        language_groups.items()
    ):

        precision = sum(
            r["precision"]
            for r in group
        ) / len(group)

        recall = sum(
            r["recall"]
            for r in group
        ) / len(group)

        f1 = sum(
            r["f1"]
            for r in group
        ) / len(group)

        language_summary[language] = {
            "records": len(group),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

        print(f"\n{language.upper()}")

        print(
            f"  Records   : {len(group)}"
        )

        print(
            f"  Precision : {precision:.4f}"
        )

        print(
            f"  Recall    : {recall:.4f}"
        )

        print(
            f"  F1        : {f1:.4f}"
        )

    # ========================================================
    # Concept-level analysis
    # ========================================================

    concept_stats = defaultdict(
        lambda: {
            "expected": 0,
            "correct": 0,
            "missed": 0,
            "false_positive": 0,
        }
    )

    for result in results:

        for concept in result["expected"]:
            concept_stats[concept][
                "expected"
            ] += 1

        for concept in result["correct"]:
            concept_stats[concept][
                "correct"
            ] += 1

        for concept in result["missed"]:
            concept_stats[concept][
                "missed"
            ] += 1

        for concept in result["false_positive"]:
            concept_stats[concept][
                "false_positive"
            ] += 1

    print("\n" + "=" * 75)
    print("CONCEPT-LEVEL ANALYSIS")
    print("=" * 75)

    for concept in sorted(
        concept_stats
    ):

        stats = concept_stats[concept]

        print(f"\n{concept}")

        print(
            f"  Expected       : "
            f"{stats['expected']}"
        )

        print(
            f"  Correct        : "
            f"{stats['correct']}"
        )

        print(
            f"  Missed         : "
            f"{stats['missed']}"
        )

        print(
            f"  False Positive : "
            f"{stats['false_positive']}"
        )

    # ========================================================
    # Focus concepts
    # ========================================================

    print("\n" + "=" * 75)
    print("FOCUS CONCEPTS")
    print("=" * 75)

    for concept in FOCUS_CONCEPTS:

        stats = concept_stats[concept]

        print(f"\n{concept}")

        print(
            f"  Expected       : "
            f"{stats['expected']}"
        )

        print(
            f"  Correct        : "
            f"{stats['correct']}"
        )

        print(
            f"  Missed         : "
            f"{stats['missed']}"
        )

        print(
            f"  False Positive : "
            f"{stats['false_positive']}"
        )

    # ========================================================
    # Common missed concepts
    # ========================================================

    missed_counter = Counter()

    false_positive_counter = Counter()

    for result in results:

        missed_counter.update(
            result["missed"]
        )

        false_positive_counter.update(
            result["false_positive"]
        )

    print("\n" + "=" * 75)
    print("MOST MISSED CONCEPTS")
    print("=" * 75)

    for concept, count in (
        missed_counter.most_common(10)
    ):

        print(
            f"{concept:45s} {count}"
        )

    print("\n" + "=" * 75)
    print("MOST COMMON FALSE POSITIVES")
    print("=" * 75)

    for concept, count in (
        false_positive_counter.most_common(10)
    ):

        print(
            f"{concept:45s} {count}"
        )

    # ========================================================
    # Record categories
    # ========================================================

    perfect_records = []
    partial_records = []
    zero_correct_records = []

    for result in results:

        correct_count = len(
            result["correct"]
        )

        if correct_count == len(
            result["expected"]
        ):
            perfect_records.append(result)

        elif correct_count > 0:
            partial_records.append(result)

        else:
            zero_correct_records.append(result)

    print("\n" + "=" * 75)
    print("RECORD CATEGORIES")
    print("=" * 75)

    print(
        f"All expected concepts found : "
        f"{len(perfect_records)}"
    )

    print(
        f"Partially correct            : "
        f"{len(partial_records)}"
    )

    print(
        f"No expected concept found    : "
        f"{len(zero_correct_records)}"
    )

    # ========================================================
    # Detailed problematic records
    # ========================================================

    print("\n" + "=" * 75)
    print("PROBLEMATIC RECORDS")
    print("=" * 75)

    problematic = [
        result
        for result in results
        if (
            result["missed"]
            or result["false_positive"]
        )
    ]

    for result in problematic:

        print("\n" + "-" * 75)

        print(
            f"{result['ID']} "
            f"[{result['language']}]"
        )

        print(
            "Expected : "
            + ", ".join(
                result["expected"]
            )
        )

        print(
            "Top-2    : "
            + ", ".join(
                result["predicted"]
            )
        )

        print(
            "Correct  : "
            + (
                ", ".join(
                    result["correct"]
                )
                if result["correct"]
                else "None"
            )
        )

        print(
            "Missed   : "
            + (
                ", ".join(
                    result["missed"]
                )
                if result["missed"]
                else "None"
            )
        )

        print(
            "FP       : "
            + (
                ", ".join(
                    result["false_positive"]
                )
                if result["false_positive"]
                else "None"
            )
        )

        print(
            "Scores   : "
            + " | ".join(
                f"{item['concept']}="
                f"{item['score']:.4f}"
                for item in result["scores"]
            )
        )

    # ========================================================
    # Save
    # ========================================================

    output = {
        "model": data["model"],
        "strategy": "Top-2",
        "total_records": len(results),

        "overall": {
            "precision": (
                total_precision
                / len(results)
            ),
            "recall": (
                total_recall
                / len(results)
            ),
            "f1": (
                total_f1
                / len(results)
            ),
        },

        "language_summary":
            language_summary,

        "concept_stats":
            dict(concept_stats),

        "record_categories": {
            "all_expected_found":
                len(perfect_records),
            "partially_correct":
                len(partial_records),
            "no_expected_found":
                len(zero_correct_records),
        },

        "records": results,
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUTPUT_FILE,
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
    print("ANALYSIS SAVED")
    print("=" * 75)

    print(OUTPUT_FILE)

    print(
        "\nTop-2 record-level analysis "
        "completed."
    )


if __name__ == "__main__":
    main()