"""
Inspect Concept Discovery Error Cases
=====================================

Reads error_analysis.json and prints representative errors
for manual inspection.

Focus:
1. E5 false positives
2. MPNet Tribal Development false positives
3. E5 Education false positives
4. Common failures across all models
"""

import json
from pathlib import Path


INPUT_FILE = Path(
    "data/final/concept_model_evaluation/error_analysis.json"
)


def load_json(path):
    with path.open(
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)


def print_separator():
    print("\n" + "=" * 80)


def show_record_errors(
    model_name,
    model_data,
    concept_filter=None,
    limit=10
):
    errors = model_data.get(
        "record_errors",
        []
    )

    selected = []

    for error in errors:

        false_positives = set(
            error.get(
                "false_positives",
                []
            )
        )

        if (
            concept_filter is None
            or concept_filter in false_positives
        ):
            selected.append(error)

        if len(selected) >= limit:
            break

    print_separator()

    print(
        f"{model_name}"
    )

    if concept_filter:
        print(
            f"False positive focus: "
            f"{concept_filter}"
        )

    print(
        f"Showing records: "
        f"{len(selected)}"
    )

    for index, error in enumerate(
        selected,
        start=1
    ):

        print("\n" + "-" * 80)

        print(
            f"{index}. ID: "
            f"{error['ID']}"
        )

        print(
            f"Language: "
            f"{error['language']}"
        )

        print(
            "Expected:"
        )

        for concept in error[
            "expected"
        ]:
            print(
                f"  ✓ {concept}"
            )

        print(
            "Top-3 Predicted:"
        )

        for concept in error[
            "predicted"
        ]:
            print(
                f"  → {concept}"
            )

        print(
            "Correct:"
        )

        for concept in error[
            "correct"
        ]:
            print(
                f"  ✓ {concept}"
            )

        print(
            "Missed:"
        )

        for concept in error[
            "missed"
        ]:
            print(
                f"  ✗ {concept}"
            )

        print(
            "False Positives:"
        )

        for concept in error[
            "false_positives"
        ]:
            print(
                f"  ✗ {concept}"
            )


def show_common_failures(
    common_failures,
    limit=10
):

    print_separator()

    print(
        "COMMON FAILURES ACROSS ALL MODELS"
    )

    print(
        f"Showing records: "
        f"{min(limit, len(common_failures))}"
    )

    for index, failure in enumerate(
        common_failures[:limit],
        start=1
    ):

        print("\n" + "-" * 80)

        print(
            f"{index}. ID: "
            f"{failure['ID']}"
        )

        print(
            "Common missed:"
        )

        for concept in failure[
            "common_missed"
        ]:
            print(
                f"  ✗ {concept}"
            )

        print(
            "Common false positives:"
        )

        for concept in failure[
            "common_false_positives"
        ]:
            print(
                f"  ✗ {concept}"
            )


def main():

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"File not found: {INPUT_FILE}"
        )

    data = load_json(
        INPUT_FILE
    )

    models = data[
        "models"
    ]

    # --------------------------------------------------------
    # 1. E5 general errors
    # --------------------------------------------------------

    show_record_errors(
        "Multilingual-E5 - Representative Errors",
        models[
            "Multilingual-E5"
        ],
        limit=10
    )

    # --------------------------------------------------------
    # 2. MPNet Tribal Development
    # --------------------------------------------------------

    show_record_errors(
        "Multilingual-MPNet",
        models[
            "Multilingual-MPNet"
        ],
        concept_filter="Tribal Development",
        limit=10
    )

    # --------------------------------------------------------
    # 3. E5 Education
    # --------------------------------------------------------

    show_record_errors(
        "Multilingual-E5",
        models[
            "Multilingual-E5"
        ],
        concept_filter="Education",
        limit=10
    )

    # --------------------------------------------------------
    # 4. Common failures
    # --------------------------------------------------------

    show_common_failures(
        data[
            "common_failures"
        ],
        limit=10
    )

    print_separator()

    print(
        "Inspection completed."
    )


if __name__ == "__main__":
    main()
    