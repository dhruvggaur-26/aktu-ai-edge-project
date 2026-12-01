import json
import sys
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.nlp.concepts import discover_concepts

INPUT_PATH = PROJECT_ROOT / "data/evaluation/concept_eval_30.jsonl"
RESULTS_PATH = PROJECT_ROOT / "reports/concept_eval_30_results.jsonl"
SUMMARY_PATH = PROJECT_ROOT / "reports/concept_eval_30_summary.json"

OTHER_LABEL = "Other / Unclear"


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def accuracy_metrics(records):
    if not records:
        return {
            "evaluated": 0,
            "top1_correct": 0,
            "top1_accuracy_percent": None,
            "top2_correct": 0,
            "top2_accuracy_percent": None,
        }

    top1 = sum(
        r["expected_primary_concept"] == r["predictions"][0]["concept"]
        for r in records
    )
    top2 = sum(
        r["expected_primary_concept"]
        in [p["concept"] for p in r["predictions"][:2]]
        for r in records
    )

    n = len(records)
    return {
        "evaluated": n,
        "top1_correct": top1,
        "top1_accuracy_percent": round(100 * top1 / n, 2),
        "top2_correct": top2,
        "top2_accuracy_percent": round(100 * top2 / n, 2),
    }


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {INPUT_PATH}")

    # Never overwrite previous evaluation results.
    if RESULTS_PATH.exists() or SUMMARY_PATH.exists():
        raise FileExistsError(
            "Evaluation output already exists. Rename or back up the old "
            "results before running again."
        )

    records = load_jsonl(INPUT_PATH)

    if len(records) != 30:
        raise ValueError(f"Expected 30 records, found {len(records)}.")

    if any(r.get("label_status") != "labeled" for r in records):
        raise ValueError("Some records are not labeled yet.")

    seen_ids = [str(r["ID"]) for r in records]
    if len(set(seen_ids)) != len(seen_ids):
        raise ValueError("Duplicate IDs found in evaluation dataset.")

    evaluated_results = []

    for index, record in enumerate(records, start=1):
        text = record.get("Text", "")
        language = record.get("Language", "")
        expected = record.get("expected_primary_concept", "")

        if not text.strip():
            raise ValueError(f"Empty Text for ID {record['ID']}.")

        if not expected:
            raise ValueError(f"Missing expected label for ID {record['ID']}.")

        prediction = discover_concepts(text=text, language=language)

        result = {
            "ID": record["ID"],
            "Language": language,
            "Title": record.get("Title", ""),
            "expected_primary_concept": expected,
            "predictions": prediction["concepts"],
            "label_status": record["label_status"],
        }
        evaluated_results.append(result)

        top = prediction["concepts"][0]["concept"]
        print(f"[{index}/30] {record['ID']} | Expected: {expected} | Top-1: {top}")

    # Separate taxonomy labels from Other / Unclear.
    in_scope = [
        r for r in evaluated_results
        if r["expected_primary_concept"] != OTHER_LABEL
    ]
    out_of_scope = [
        r for r in evaluated_results
        if r["expected_primary_concept"] == OTHER_LABEL
    ]

    by_language = defaultdict(list)
    for record in in_scope:
        by_language[record["Language"]].append(record)

    summary = {
        "total_records": len(evaluated_results),
        "in_taxonomy_records": len(in_scope),
        "other_unclear_records": len(out_of_scope),
        "overall_in_taxonomy_metrics": accuracy_metrics(in_scope),
        "language_metrics": {
            language: accuracy_metrics(items)
            for language, items in sorted(by_language.items())
        },
        "other_unclear_cases": [
            {
                "ID": r["ID"],
                "Title": r["Title"],
                "predictions": r["predictions"],
            }
            for r in out_of_scope
        ],
        "methodology": (
            "Top-1 and top-2 accuracy are calculated only on human labels "
            "that belong to the existing concept taxonomy. Other / Unclear "
            "records are reported separately because the model always "
            "returns concepts from the taxonomy."
        ),
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with RESULTS_PATH.open("w", encoding="utf-8", newline="\n") as f:
        for result in evaluated_results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")

    with SUMMARY_PATH.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print("\n========== EVALUATION SUMMARY ==========")
    print(f"Total records: {summary['total_records']}")
    print(f"In-taxonomy records: {summary['in_taxonomy_records']}")
    print(f"Other / Unclear: {summary['other_unclear_records']}")

    metrics = summary["overall_in_taxonomy_metrics"]
    print(f"Top-1 accuracy: {metrics['top1_accuracy_percent']}%")
    print(f"Top-2 accuracy: {metrics['top2_accuracy_percent']}%")

    print("\nLanguage-wise results:")
    for language, metrics in summary["language_metrics"].items():
        print(
            f"{language}: n={metrics['evaluated']}, "
            f"top-1={metrics['top1_accuracy_percent']}%, "
            f"top-2={metrics['top2_accuracy_percent']}%"
        )

    print(f"\nDetailed predictions: {RESULTS_PATH}")
    print(f"Summary report: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
