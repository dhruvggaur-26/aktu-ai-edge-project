import json
import sys
from pathlib import Path

import torch
from sentence_transformers import util

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.nlp import concepts as cm

INPUT_PATH = PROJECT_ROOT / "data/evaluation/concept_eval_30.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "reports/title_body_eval_30.jsonl"
SUMMARY_PATH = PROJECT_ROOT / "reports/title_body_eval_30_summary.json"

TITLE_WEIGHT = 0.4
BODY_WEIGHT = 0.6
OTHER_LABEL = "Other / Unclear"


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def accuracy(records):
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
        raise FileNotFoundError(INPUT_PATH)

    if OUTPUT_PATH.exists() or SUMMARY_PATH.exists():
        raise FileExistsError(
            "Experiment output already exists. Rename or back up existing "
            "title_body_eval_30 files before rerunning."
        )

    records = load_jsonl(INPUT_PATH)
    if len(records) != 30:
        raise ValueError(f"Expected 30 records, found {len(records)}.")

    if any(r.get("label_status") != "labeled" for r in records):
        raise ValueError("Some records are not labeled.")

    model = cm.get_concept_model()
    concept_embeddings = cm._get_concept_embeddings(model)

    results = []

    for i, r in enumerate(records, start=1):
        title = (r.get("Title") or "").strip()
        full_text = (r.get("Text") or "").strip()

        if not title or not full_text:
            raise ValueError(f"Missing title or text for ID {r['ID']}.")

        # Remove the title from the body where possible to reduce duplication.
        if full_text.startswith(title):
            body = full_text[len(title):].strip()
        else:
            body = full_text

        if not body:
            body = full_text

        title_embedding = cm._get_document_embedding(model, title)
        body_embedding = cm._get_document_embedding(model, body)

        ranked_title = cm._score_concepts(title_embedding, concept_embeddings)
        ranked_body = cm._score_concepts(body_embedding, concept_embeddings)

        title_scores = {x["concept"]: x["score"] for x in ranked_title}
        body_scores = {x["concept"]: x["score"] for x in ranked_body}

        combined = []
        for name in title_scores:
            score = TITLE_WEIGHT * title_scores[name] + BODY_WEIGHT * body_scores[name]
            combined.append({
                "concept": name,
                "score": round(score, 4),
                "title_score": title_scores[name],
                "body_score": body_scores[name],
            })

        combined.sort(key=lambda x: x["score"], reverse=True)

        results.append({
            "ID": r["ID"],
            "Language": r["Language"],
            "Title": title,
            "expected_primary_concept": r["expected_primary_concept"],
            "predictions": combined[:2],
            "label_status": r["label_status"],
        })

        print(
            f"[{i}/30] {r['ID']} | "
            f"Expected: {r['expected_primary_concept']} | "
            f"Top-1: {combined[0]['concept']}"
        )

    in_scope = [
        r for r in results
        if r["expected_primary_concept"] != OTHER_LABEL
    ]

    other_unclear = [
        r for r in results
        if r["expected_primary_concept"] == OTHER_LABEL
    ]

    by_language = {}
    for language in sorted({r["Language"] for r in in_scope}):
        by_language[language] = accuracy([
            r for r in in_scope if r["Language"] == language
        ])

    summary = {
        "total_records": len(results),
        "in_taxonomy_records": len(in_scope),
        "other_unclear_records": len(other_unclear),
        "title_weight": TITLE_WEIGHT,
        "body_weight": BODY_WEIGHT,
        "metrics": accuracy(in_scope),
        "language_metrics": by_language,
        "methodology": (
            "Experimental title/body weighted scoring. Uses existing concept "
            "embeddings and taxonomy. Other / Unclear records excluded from "
            "standard accuracy. Exploratory results only."
        ),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8", newline="\n") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with SUMMARY_PATH.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print("\n========== TITLE + BODY EXPERIMENT ==========")
    print(f"Records: {summary['total_records']}")
    print(f"In-taxonomy: {summary['in_taxonomy_records']}")
    print(f"Other / Unclear: {summary['other_unclear_records']}")
    print(f"Top-1: {summary['metrics']['top1_accuracy_percent']}%")
    print(f"Top-2: {summary['metrics']['top2_accuracy_percent']}%")

    print("\nLanguage-wise:")
    for lang, metrics in summary["language_metrics"].items():
        print(
            f"{lang}: n={metrics['evaluated']}, "
            f"top-1={metrics['top1_accuracy_percent']}%, "
            f"top-2={metrics['top2_accuracy_percent']}%"
        )

    print(f"\nDetailed results: {OUTPUT_PATH}")
    print(f"Summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
