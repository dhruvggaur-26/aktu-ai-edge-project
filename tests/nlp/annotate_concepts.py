"""
Annotate Concept Evaluation Dataset

Adds verified Expected_Concepts to the selected evaluation records.
The original candidate dataset is never modified.
"""

import json
from pathlib import Path


INPUT_FILE = Path(
    "data/final/concept_evaluation_candidates.jsonl"
)

OUTPUT_FILE = Path(
    "data/final/concept_evaluation_annotated.jsonl"
)


CONCEPT_ANNOTATIONS = {

    # =========================
    # Batch 1: Records 1-20
    # =========================

    "PMIndia_HI_026": [
        "Culture & Heritage",
        "Education",
    ],

    "DDNews_HI_033": [
        "Employment & Skill Development",
        "Sports & Youth Development",
    ],

    "PMIndia_HI_009": [
        "International Relations & Diplomacy",
        "Economy & Finance",
        "Defence & Security",
    ],

    "DDNews_HI_081": [
        "Economy & Finance",
        "Digital Transformation",
    ],

    "PMIndia_HI_056": [
        "International Relations & Diplomacy",
        "Culture & Heritage",
        "Economy & Finance",
    ],

    "DDNews_HI_078": [
        "Industry & Manufacturing",
        "Infrastructure & Transport",
        "Science & Technology",
    ],

    "NewsOnAir_HI_036": [
        "Defence & Security",
        "Industry & Manufacturing",
        "Science & Technology",
    ],

    "2307875": [
        "Infrastructure & Transport",
    ],

    "2305547": [
        "Energy",
        "Defence & Security",
    ],

    "2307818": [
        "Employment & Skill Development",
        "Education",
        "Infrastructure & Transport",
    ],

    "NewsOnAir_HI_015": [
        "Environment & Climate",
    ],

    "2305790": [
        "International Relations & Diplomacy",
        "Defence & Security",
    ],

    "NewsOnAir_HI_031": [
        "Defence & Security",
        "International Relations & Diplomacy",
    ],

    "NewsOnAir_HI_096": [
        "International Relations & Diplomacy",
        "Economy & Finance",
    ],

    "DDNews_HI_021": [
        "Sports & Youth Development",
        "International Relations & Diplomacy",
    ],

    "NewsOnAir_HI_090": [
        "Industry & Manufacturing",
        "Science & Technology",
        "Economy & Finance",
    ],

    "2306101": [
        "Governance & Public Administration",
    ],

    "2308019": [
        "Law & Justice",
        "Governance & Public Administration",
    ],

    "2305373": [
        "Economy & Finance",
    ],

    "2306109": [
        "Healthcare & Public Health",
        "Social Welfare & Inclusion",
        "Employment & Skill Development",
    ],


    # =========================
    # Batch 2: Records 21-40
    # =========================

    "PMIndia_EN_026": [
        "Governance & Public Administration",
    ],

    "PIB_EN_044": [
        "Governance & Public Administration",
    ],

    "PIB_EN_018": [
        "Education",
        "Culture & Heritage",
    ],

    "NewsOnAir_EN_036": [
        "Infrastructure & Transport",
    ],

    "PIB_EN_009": [
        "Governance & Public Administration",
    ],

    "MYSCHEME_EN_055": [
        "Education",
        "Agriculture & Rural Development",
        "Social Welfare & Inclusion",
    ],

    "PIB_EN_062": [
        "Environment & Climate",
    ],

    "PIB_EN_054": [
        "Sports & Youth Development",
    ],

    "PMIndia_EN_007": [
        "Sports & Youth Development",
    ],

    "NewsOnAir_EN_054": [
        "Energy",
        "Social Welfare & Inclusion",
        "Digital Transformation",
    ],

    "MYSCHEME_EN_058": [
        "Education",
        "Digital Transformation",
        "Social Welfare & Inclusion",
    ],

    "PMIndia_EN_036": [
        "Governance & Public Administration",
    ],

    "MYSCHEME_EN_020": [
        "Housing & Basic Services",
        "Social Welfare & Inclusion",
    ],

    "MYSCHEME_EN_098": [
        "Agriculture & Rural Development",
        "Employment & Skill Development",
        "Industry & Manufacturing",
    ],

    "PMIndia_EN_082": [
        "International Relations & Diplomacy",
    ],

    "NewsOnAir_EN_043": [
        "Law & Justice",
        "Governance & Public Administration",
    ],

    "PIB_EN_039": [
        "Science & Technology",
        "Education",
    ],

    "PIB_EN_013": [
        "Culture & Heritage",
    ],

    "PMIndia_EN_058": [
        "Agriculture & Rural Development",
        "Culture & Heritage",
    ],

    "NewsOnAir_EN_070": [
        "International Relations & Diplomacy",
        "Economy & Finance",
        "Energy",
        "Infrastructure & Transport",
    ],

        # =========================
    # Batch 3: Records 41-60
    # =========================

    "LokBhavan_MR_102": [
        "Culture & Heritage",
    ],

    "LokBhavan_MR_098": [
        "Sports & Youth Development",
        "Education",
    ],

    "LokBhavan_MR_014": [
        "Healthcare & Public Health",
        "Social Welfare & Inclusion",
        "Sports & Youth Development",
    ],

    "MahaSamvad_MR_012": [
        "Governance & Public Administration",
        "Social Welfare & Inclusion",
    ],

    "LokBhavan_MR_060": [
        "Healthcare & Public Health",
        "Education",
    ],

    "LokBhavan_MR_088": [
        "Healthcare & Public Health",
        "Sports & Youth Development",
    ],

    "LokBhavan_MR_045": [
        "Education",
        "Science & Technology",
        "Agriculture & Rural Development",
        "Employment & Skill Development",
    ],

    "MahaSamvad_MR_015": [
        "Infrastructure & Transport",
        "Environment & Climate",
    ],

    "LokBhavan_MR_252": [
        "International Relations & Diplomacy",
        "Culture & Heritage",
        "Science & Technology",
    ],

    "LokBhavan_MR_160": [
        "Social Welfare & Inclusion",
        "Culture & Heritage",
    ],

    "LokBhavan_MR_125": [
        "Social Welfare & Inclusion",
        "Defence & Security",
        "Education",
        "Sports & Youth Development",
    ],

    "LokBhavan_MR_041": [
        "Culture & Heritage",
    ],

    "LokBhavan_MR_156": [
        "Education",
        "Governance & Public Administration",
    ],

    "LokBhavan_MR_218": [
        "Tribal Development",
        "Social Welfare & Inclusion",
        "Culture & Heritage",
        "Healthcare & Public Health",
    ],

    "LokBhavan_MR_209": [
        "Governance & Public Administration",
    ],

    "LokBhavan_MR_175": [
        "Culture & Heritage",
        "Healthcare & Public Health",
    ],

    "LokBhavan_MR_266": [
        "Sports & Youth Development",
        "Culture & Heritage",
        "Education",
    ],

    "LokBhavan_MR_253": [
        "Culture & Heritage",
    ],

    "LokBhavan_MR_044": [
        "Culture & Heritage",
    ],

    "LokBhavan_MR_112": [
        "Healthcare & Public Health",
        "Social Welfare & Inclusion",
    ],
}


def load_jsonl(path):
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):

            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {exc}"
                ) from exc

    return records


def save_jsonl(path, records):

    with path.open("w", encoding="utf-8") as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                )
                + "\n"
            )


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    records = load_jsonl(INPUT_FILE)

    print(f"Loaded records: {len(records)}")

    annotated_count = 0
    annotated_ids = set()

    for record in records:

        record_id = record.get("ID")

        if record_id in CONCEPT_ANNOTATIONS:

            record["Expected_Concepts"] = (
                CONCEPT_ANNOTATIONS[record_id]
            )

            annotated_count += 1
            annotated_ids.add(record_id)

    missing_ids = (
        set(CONCEPT_ANNOTATIONS.keys())
        - annotated_ids
    )

    if missing_ids:

        raise ValueError(
            "These annotation IDs were not found:\n"
            + "\n".join(sorted(missing_ids))
        )

    save_jsonl(
        OUTPUT_FILE,
        records
    )

    print(
        f"Annotated records : {annotated_count}"
    )

    print(
        f"Output records    : {len(records)}"
    )

    print(
        f"Output file       : {OUTPUT_FILE}"
    )

    # =========================
    # Validation
    # =========================

    output_records = load_jsonl(
        OUTPUT_FILE
    )

    assert len(output_records) == len(records)

    verified_count = 0
    empty_unannotated = 0

    for record in output_records:

        record_id = record.get("ID")

        if record_id in CONCEPT_ANNOTATIONS:

            expected = record.get(
                "Expected_Concepts"
            )

            assert expected == (
                CONCEPT_ANNOTATIONS[record_id]
            )

            assert isinstance(
                expected,
                list
            )

            assert len(expected) >= 1

            verified_count += 1

        else:

            # Records outside Batch 1 + Batch 2 + Batch 3
            # should remain unannotated.
            if record.get("Expected_Concepts") != []:
                raise AssertionError(
                    f"Unexpected annotation for ID: {record_id}"
                )

            empty_unannotated += 1

    assert verified_count == 60

    assert empty_unannotated == 0

    print(
        f"Verified annotated : {verified_count}"
    )

    print(
        f"Remaining pending   : {empty_unannotated}"
    )

    print(
        "Annotation validation: PASSED"
    )


if __name__ == "__main__":
    main()