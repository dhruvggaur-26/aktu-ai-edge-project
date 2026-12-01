

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from sentence_transformers import util
import src.nlp.concepts as cm



INPUT_PATH = Path("data/final/government_data_tokenized.jsonl")
OUTPUT_PATH = Path("reports/title_body_experiment.json")

TITLE_WEIGHT = 0.4
BODY_WEIGHT = 0.6

EXPECTED = {
    "Gov_001": "Economy & Finance",
    "MYSCHEME_EN_005": "Social Welfare & Inclusion",
    "MYSCHEME_EN_007": "Defence & Security",
    "MYSCHEME_EN_011": "Economy & Finance",
    "MYSCHEME_EN_020": "Housing & Basic Services",
    "MYSCHEME_EN_034": "Employment & Skill Development",
}


def score_all_concepts(document_embedding, concept_embeddings):
    rows = []

    for name, parts in concept_embeddings.items():
        description_score = util.cos_sim(
            document_embedding, parts["description"]
        ).item()

        include_score = util.cos_sim(
            document_embedding, parts["include"]
        ).item()

        score = (
            cm.DESCRIPTION_WEIGHT * description_score
            + cm.INCLUDE_WEIGHT * include_score
        )

        rows.append({
            "concept": name,
            "score": score,
        })

    return sorted(rows, key=lambda row: row["score"], reverse=True)


def main():
    with INPUT_PATH.open("r", encoding="utf-8") as f:
        records = {
            record["ID"]: record
            for line in f
            if line.strip()
            for record in [json.loads(line)]
            if record.get("ID") in EXPECTED
        }

    model = cm.get_concept_model()
    concept_embeddings = cm._get_concept_embeddings(model)

    results = []

    for record_id, expected in EXPECTED.items():
        record = records.get(record_id)

        if record is None:
            print(f"Missing record: {record_id}")
            continue

        title = record.get("Title", "").strip()
        body = record.get("Text", "").strip()

        if not title or not body:
            print(f"Skipping empty title/body: {record_id}")
            continue

        title_embedding = cm._get_document_embedding(model, title)
        body_embedding = cm._get_document_embedding(model, body)

        title_scores = score_all_concepts(
            title_embedding, concept_embeddings
        )
        body_scores = score_all_concepts(
            body_embedding, concept_embeddings
        )

        title_by_name = {
            row["concept"]: row["score"] for row in title_scores
        }
        body_by_name = {
            row["concept"]: row["score"] for row in body_scores
        }

        combined = []

        for name in concept_embeddings:
            score = (
                TITLE_WEIGHT * title_by_name[name]
                + BODY_WEIGHT * body_by_name[name]
            )
            combined.append({
                "concept": name,
                "score": round(score, 4),
            })

        combined.sort(
            key=lambda row: row["score"], reverse=True
        )

        title_rank = next(
            i for i, row in enumerate(title_scores, 1)
            if row["concept"] == expected
        )
        body_rank = next(
            i for i, row in enumerate(body_scores, 1)
            if row["concept"] == expected
        )
        combined_rank = next(
            i for i, row in enumerate(combined, 1)
            if row["concept"] == expected
        )

        print("\n" + "=" * 65)
        print(record_id, "-", title)
        print("Expected:", expected)
        print("Title-only rank:", title_rank)
        print("Body-only rank:", body_rank)
        print("Combined rank:", combined_rank)
        print("Combined top 3:")

        for row in combined[:3]:
            print(f'  {row["score"]:.4f}  {row["concept"]}')

        results.append({
            "ID": record_id,
            "title": title,
            "expected": expected,
            "title_rank": title_rank,
            "body_rank": body_rank,
            "combined_rank": combined_rank,
            "combined_top3": combined[:3],
        })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    n = len(results)
    top1 = sum(row["combined_rank"] == 1 for row in results)
    top2 = sum(row["combined_rank"] <= 2 for row in results)

    print("\n" + "=" * 65)
    print(f"Title weight: {TITLE_WEIGHT:.1f}")
    print(f"Body weight: {BODY_WEIGHT:.1f}")
    print(f"Combined top-1: {top1}/{n}")
    print(f"Combined top-2: {top2}/{n}")
    print("Report saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
