import json
from pathlib import Path
from collections import Counter


BASE_DIR = Path(__file__).resolve().parents[2]

DESCRIPTION_FILE = (
    BASE_DIR
    / "data"
    / "final"
    / "concept_rich_evaluation"
    / "description_multilingual_e5.json"
)

INCLUDE_FILE = (
    BASE_DIR
    / "data"
    / "final"
    / "concept_rich_evaluation"
    / "description_include_multilingual_e5.json"
)

HYBRID_FILE = (
    BASE_DIR
    / "data"
    / "final"
    / "concept_rich_evaluation"
    / "e5_hybrid_scoring_comparison.json"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "final"
    / "concept_rich_evaluation"
    / "e5_hybrid_record_comparison.json"
)

TARGET_STRATEGY = "0.6D_0.4I"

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


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_records(data):
    """
    Extract records from the different evaluation JSON formats.
    """

    if isinstance(data, list):
        return data

    if isinstance(data, dict):

        # Hybrid format:
        # {
        #   "configurations": {
        #       "0.6D_0.4I": {
        #           "records": [...]
        #       }
        #   }
        # }
        if "configurations" in data:
            configurations = data["configurations"]

            if TARGET_STRATEGY not in configurations:
                raise KeyError(
                    f"{TARGET_STRATEGY} not found in configurations."
                )

            return configurations[TARGET_STRATEGY]["records"]

        # Generic format
        if "records" in data:
            return data["records"]

    raise ValueError(
        f"Could not extract records from JSON structure: "
        f"{type(data)}"
    )


def normalize_record(record):
    record_id = (
        record.get("ID")
        or record.get("id")
        or record.get("record_id")
    )

    if record_id is None:
        raise KeyError(f"Record ID missing: {record}")

    expected = (
        record.get("expected_concepts")
        or record.get("Expected_Concepts")
        or record.get("expected")
    )

    if expected is None:
        raise KeyError(
            f"Expected concepts missing for {record_id}"
        )

    predictions = (
        record.get("top_predictions")
        or record.get("predictions")
        or record.get("ranked_predictions")
    )

    if predictions is None:
        raise KeyError(
            f"Predictions missing for {record_id}"
        )

    normalized_predictions = []

    for item in predictions:

        if isinstance(item, str):
            normalized_predictions.append({
                "concept": item,
                "score": None,
            })

        else:
            normalized_predictions.append({
                "concept": (
                    item.get("concept")
                    or item.get("name")
                    or item.get("label")
                ),
                "score": item.get("score"),
            })

    return {
        "id": record_id,
        "language": record.get("language"),
        "expected": set(expected),
        "predictions": normalized_predictions,
    }


def load_normalized_records(path):
    data = load_json(path)
    records = extract_records(data)

    result = {}

    for record in records:
        normalized = normalize_record(record)
        result[normalized["id"]] = normalized

    return result


def evaluate(expected, predictions):
    predicted = {
        item["concept"]
        for item in predictions
    }

    correct = expected & predicted
    missed = expected - predicted
    false_positive = predicted - expected

    return {
        "correct": sorted(correct),
        "missed": sorted(missed),
        "false_positive": sorted(false_positive),
        "correct_count": len(correct),
        "missed_count": len(missed),
        "false_positive_count": len(false_positive),
    }


def main():

    print("=" * 75)
    print("E5 RECORD-LEVEL HYBRID ANALYSIS")
    print("=" * 75)

    print("\nLoading saved evaluation results...")

    description_records = load_normalized_records(
        DESCRIPTION_FILE
    )

    include_records = load_normalized_records(
        INCLUDE_FILE
    )

    hybrid_records = load_normalized_records(
        HYBRID_FILE
    )

    common_ids = (
        set(description_records)
        & set(include_records)
        & set(hybrid_records)
    )

    print(
        f"\nDescription records : "
        f"{len(description_records)}"
    )

    print(
        f"Include records     : "
        f"{len(include_records)}"
    )

    print(
        f"Hybrid records      : "
        f"{len(hybrid_records)}"
    )

    print(
        f"Common records      : "
        f"{len(common_ids)}"
    )

    comparison = []

    for record_id in sorted(common_ids):

        d = description_records[record_id]
        i = include_records[record_id]
        h = hybrid_records[record_id]

        expected = d["expected"]

        d_eval = evaluate(
            expected,
            d["predictions"][:3]
        )

        i_eval = evaluate(
            expected,
            i["predictions"][:3]
        )

        h_eval = evaluate(
            expected,
            h["predictions"][:3]
        )

        d_correct = d_eval["correct_count"]
        i_correct = i_eval["correct_count"]
        h_correct = h_eval["correct_count"]

        baseline_best = max(
            d_correct,
            i_correct
        )

        baseline_worst = min(
            d_correct,
            i_correct
        )

        if h_correct > baseline_best:
            outcome = "HYBRID_BETTER"

        elif h_correct < baseline_worst:
            outcome = "HYBRID_WORSE"

        else:
            outcome = "TIED"

        comparison.append({
            "id": record_id,
            "language": d["language"],
            "expected": sorted(expected),

            "description": {
                **d_eval,
                "predictions": d["predictions"][:3],
            },

            "include": {
                **i_eval,
                "predictions": i["predictions"][:3],
            },

            "hybrid": {
                **h_eval,
                "predictions": h["predictions"][:3],
            },

            "outcome": outcome,
        })

    # ------------------------------------------------------------
    # Record-level summary
    # ------------------------------------------------------------

    outcome_counts = Counter(
        item["outcome"]
        for item in comparison
    )

    print("\n" + "=" * 75)
    print("RECORD-LEVEL SUMMARY")
    print("=" * 75)

    print(
        f"Hybrid better : "
        f"{outcome_counts['HYBRID_BETTER']}"
    )

    print(
        f"Hybrid worse  : "
        f"{outcome_counts['HYBRID_WORSE']}"
    )

    print(
        f"Tied          : "
        f"{outcome_counts['TIED']}"
    )

    # ------------------------------------------------------------
    # Language summary
    # ------------------------------------------------------------

    print("\n" + "=" * 75)
    print("LANGUAGE-LEVEL SUMMARY")
    print("=" * 75)

    for language in ["en", "hi", "mr"]:

        language_records = [
            item
            for item in comparison
            if item["language"] == language
        ]

        d_correct = sum(
            len(item["description"]["correct"])
            for item in language_records
        )

        i_correct = sum(
            len(item["include"]["correct"])
            for item in language_records
        )

        h_correct = sum(
            len(item["hybrid"]["correct"])
            for item in language_records
        )

        print(f"\n{language.upper()}")
        print(
            f"  Records           : "
            f"{len(language_records)}"
        )
        print(
            f"  Description correct: "
            f"{d_correct}"
        )
        print(
            f"  Include correct    : "
            f"{i_correct}"
        )
        print(
            f"  Hybrid correct     : "
            f"{h_correct}"
        )

    # ------------------------------------------------------------
    # Hybrid-only improvements
    # ------------------------------------------------------------

    hybrid_improved = Counter()
    hybrid_regressed = Counter()

    for item in comparison:

        d_correct = set(
            item["description"]["correct"]
        )

        i_correct = set(
            item["include"]["correct"]
        )

        h_correct = set(
            item["hybrid"]["correct"]
        )

        baseline_correct = (
            d_correct | i_correct
        )

        for concept in (
            h_correct - baseline_correct
        ):
            hybrid_improved[concept] += 1

        for concept in (
            baseline_correct - h_correct
        ):
            hybrid_regressed[concept] += 1

    print("\n" + "=" * 75)
    print("HYBRID-ONLY IMPROVEMENTS")
    print("=" * 75)

    if hybrid_improved:

        for concept, count in (
            hybrid_improved.most_common()
        ):
            print(
                f"{concept:45s} {count}"
            )

    else:
        print("None")

    print("\n" + "=" * 75)
    print("HYBRID REGRESSIONS")
    print("=" * 75)

    if hybrid_regressed:

        for concept, count in (
            hybrid_regressed.most_common()
        ):
            print(
                f"{concept:45s} {count}"
            )

    else:
        print("None")

    # ------------------------------------------------------------
    # Focus concept analysis
    # ------------------------------------------------------------

    focus_results = {}

    print("\n" + "=" * 75)
    print("FOCUS CONCEPT COMPARISON")
    print("=" * 75)

    for concept in FOCUS_CONCEPTS:

        expected_count = 0

        description_correct = 0
        include_correct = 0
        hybrid_correct = 0

        description_missed = 0
        include_missed = 0
        hybrid_missed = 0

        description_fp = 0
        include_fp = 0
        hybrid_fp = 0

        for item in comparison:

            expected = set(item["expected"])

            if concept in expected:
                expected_count += 1

            if concept in item["description"]["correct"]:
                description_correct += 1

            if concept in item["include"]["correct"]:
                include_correct += 1

            if concept in item["hybrid"]["correct"]:
                hybrid_correct += 1

            if concept in item["description"]["missed"]:
                description_missed += 1

            if concept in item["include"]["missed"]:
                include_missed += 1

            if concept in item["hybrid"]["missed"]:
                hybrid_missed += 1

            if concept in item["description"]["false_positive"]:
                description_fp += 1

            if concept in item["include"]["false_positive"]:
                include_fp += 1

            if concept in item["hybrid"]["false_positive"]:
                hybrid_fp += 1

        focus_results[concept] = {
            "expected": expected_count,

            "description": {
                "correct": description_correct,
                "missed": description_missed,
                "false_positive": description_fp,
            },

            "include": {
                "correct": include_correct,
                "missed": include_missed,
                "false_positive": include_fp,
            },

            "hybrid": {
                "correct": hybrid_correct,
                "missed": hybrid_missed,
                "false_positive": hybrid_fp,
            },
        }

        print(f"\n{concept}")

        print(
            f"  Expected : "
            f"{expected_count}"
        )

        print(
            f"  Correct  : "
            f"Desc={description_correct}, "
            f"Include={include_correct}, "
            f"Hybrid={hybrid_correct}"
        )

        print(
            f"  Missed   : "
            f"Desc={description_missed}, "
            f"Include={include_missed}, "
            f"Hybrid={hybrid_missed}"
        )

        print(
            f"  FP       : "
            f"Desc={description_fp}, "
            f"Include={include_fp}, "
            f"Hybrid={hybrid_fp}"
        )

    # ------------------------------------------------------------
    # Changed records
    # ------------------------------------------------------------

    changed_records = [
        item
        for item in comparison
        if item["outcome"] != "TIED"
    ]

    print("\n" + "=" * 75)
    print("RECORDS WHERE HYBRID CHANGED THE RESULT")
    print("=" * 75)

    print(
        f"Changed records: "
        f"{len(changed_records)}"
    )

    for item in changed_records:

        print("\n" + "-" * 75)

        print(
            f"{item['id']} "
            f"[{item['language']}] "
            f"-> {item['outcome']}"
        )

        print(
            "Expected: "
            + ", ".join(item["expected"])
        )

        print(
            "Description: "
            + ", ".join(
                item["description"]["correct"]
            )
            + " | Missed: "
            + (
                ", ".join(
                    item["description"]["missed"]
                )
                if item["description"]["missed"]
                else "None"
            )
        )

        print(
            "Include: "
            + ", ".join(
                item["include"]["correct"]
            )
            + " | Missed: "
            + (
                ", ".join(
                    item["include"]["missed"]
                )
                if item["include"]["missed"]
                else "None"
            )
        )

        print(
            "Hybrid: "
            + ", ".join(
                item["hybrid"]["correct"]
            )
            + " | Missed: "
            + (
                ", ".join(
                    item["hybrid"]["missed"]
                )
                if item["hybrid"]["missed"]
                else "None"
            )
        )

    # ------------------------------------------------------------
    # Save complete analysis
    # ------------------------------------------------------------

    output = {
        "model": "intfloat/multilingual-e5-base",
        "strategy": TARGET_STRATEGY,
        "top_k": 3,

        "total_records": len(comparison),

        "summary": {
            "hybrid_better": (
                outcome_counts["HYBRID_BETTER"]
            ),
            "hybrid_worse": (
                outcome_counts["HYBRID_WORSE"]
            ),
            "tied": (
                outcome_counts["TIED"]
            ),
        },

        "hybrid_only_improvements": dict(
            hybrid_improved
        ),

        "hybrid_regressions": dict(
            hybrid_regressed
        ),

        "focus_concepts": focus_results,

        "records": comparison,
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
        "\nRecord-level hybrid analysis "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
    