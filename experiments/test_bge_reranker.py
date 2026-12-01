"""Compare existing E5 concept ranking with BGE reranking."""

from sentence_transformers import CrossEncoder

from src.nlp.concepts import discover_concepts
from tests.nlp.concept_taxonomy import CONCEPT_TAXONOMY


MODEL_NAME = "BAAI/bge-reranker-v2-m3"

TEXT = (
    "प्रधानमंत्री सुरक्षा बीमा योजना दुर्घटना के कारण मृत्यु या "
    "विकलांगता होने पर बीमा सुरक्षा प्रदान करती है। "
    "इस योजना में वार्षिक प्रीमियम के बदले दुर्घटना बीमा कवर मिलता है।"
)

LANGUAGE = "hi"


def main():
    print("1. Running existing E5 concept discovery...")
    e5_result = discover_concepts(TEXT, LANGUAGE)
    e5_concepts = e5_result["concepts"]

    print("\nE5 top concepts:")
    for item in e5_concepts:
        print(f'{item["score"]:.4f} | {item["concept"]}')

    print("\n2. Loading BGE reranker...")
    reranker = CrossEncoder(MODEL_NAME)

    candidates = [
        concept["name"]
        for concept in CONCEPT_TAXONOMY.values()
    ]

    pairs = [[TEXT, candidate] for candidate in candidates]
    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(scores, candidates),
        key=lambda item: float(item[0]),
        reverse=True,
    )

    print("\nBGE ranking of all taxonomy concepts:")
    for score, concept in ranked:
        print(f"{float(score):.4f} | {concept}")

    print("\n3. Comparison summary")
    e5_top = [item["concept"] for item in e5_concepts]
    bge_top = [concept for _, concept in ranked[:2]]

    print("E5 top 2 :", e5_top)
    print("BGE top 2:", bge_top)
    print("Overlap  :", sorted(set(e5_top) & set(bge_top)))

    print(
        "\nNote: E5 and BGE scores are not directly comparable. "
        "This is a single-example ranking experiment, not an accuracy evaluation."
    )


if __name__ == "__main__":
    main()