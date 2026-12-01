import time

from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim


# ------------------------------------------------------------
# Candidate embedding models
# ------------------------------------------------------------

MODELS = {
    "IndicSBERT": "l3cube-pune/indic-sentence-similarity-sbert",
    "Multilingual-MPNet": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "Multilingual-E5": "intfloat/multilingual-e5-base",
}


# ------------------------------------------------------------
# Government-domain concept examples
# ------------------------------------------------------------

TEST_CASES = [
    {
        "language": "hi",
        "text": "किसानों को कृषि उत्पादन बढ़ाने के लिए आर्थिक सहायता और सब्सिडी प्रदान की जाती है।",
        "concepts": [
            "कृषि और किसान सहायता",
            "स्वास्थ्य और चिकित्सा सेवाएं",
            "शिक्षा और कौशल विकास",
        ],
    },
    {
        "language": "en",
        "text": "The government provides financial assistance and subsidies to farmers for agricultural development.",
        "concepts": [
            "Agriculture and farmer support",
            "Healthcare and medical services",
            "Education and skill development",
        ],
    },
    {
        "language": "mr",
        "text": "शेतकऱ्यांना कृषी विकासासाठी आर्थिक मदत आणि अनुदान दिले जाते.",
        "concepts": [
            "कृषी आणि शेतकरी सहाय्य",
            "आरोग्य आणि वैद्यकीय सेवा",
            "शिक्षण आणि कौशल्य विकास",
        ],
    },
]


# ------------------------------------------------------------
# Cross-language semantic pairs
# ------------------------------------------------------------

CROSS_LANGUAGE_PAIRS = [
    (
        "किसानों को कृषि विकास के लिए आर्थिक सहायता दी जाती है।",
        "The government provides financial assistance for agricultural development."
    ),
    (
        "शेतकऱ्यांना कृषी विकासासाठी आर्थिक मदत दिली जाते.",
        "The government provides financial assistance for agricultural development."
    ),
    (
        "सरकार स्वास्थ्य और चिकित्सा सेवाओं को बेहतर बना रही है।",
        "The government is improving healthcare and medical services."
    ),
]


def benchmark_model(model_name, model_path):
    print("\n")
    print("=" * 70)
    print(f"MODEL: {model_name}")
    print(f"PATH : {model_path}")
    print("=" * 70)

    start_load = time.perf_counter()

    model = SentenceTransformer(
        model_path,
        device="cpu"
    )

    load_time = time.perf_counter() - start_load

    print(
        f"Model loading time : {load_time:.2f} seconds"
    )

    # --------------------------------------------------------
    # Basic embedding benchmark
    # --------------------------------------------------------

    texts = [
        case["text"]
        for case in TEST_CASES
    ]

    start_encode = time.perf_counter()

    embeddings = model.encode(
        texts,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    encode_time = time.perf_counter() - start_encode

    print(
        f"Encoding time      : {encode_time:.2f} seconds"
    )

    print(
        f"Embedding shape    : {tuple(embeddings.shape)}"
    )

    # --------------------------------------------------------
    # Semantic similarity within languages
    # --------------------------------------------------------

    print("\nSemantic similarity:")

    for case in TEST_CASES:

        text = case["text"]

        concept_embeddings = model.encode(
            case["concepts"],
            convert_to_tensor=True,
            normalize_embeddings=True
        )

        text_embedding = model.encode(
            [text],
            convert_to_tensor=True,
            normalize_embeddings=True
        )

        similarities = cos_sim(
            text_embedding,
            concept_embeddings
        )[0]

        print(
            f"\nLanguage: {case['language']}"
        )

        for concept, score in zip(
            case["concepts"],
            similarities
        ):

            print(
                f"  {score.item():.4f}  |  {concept}"
            )

    # --------------------------------------------------------
    # Cross-language similarity
    # --------------------------------------------------------

    print("\nCross-language similarity:")

    for text_a, text_b in CROSS_LANGUAGE_PAIRS:

        embeddings_pair = model.encode(
            [
                text_a,
                text_b
            ],
            convert_to_tensor=True,
            normalize_embeddings=True
        )

        score = cos_sim(
            embeddings_pair[0],
            embeddings_pair[1]
        ).item()

        print(
            f"  {score:.4f}"
            f" | {text_a[:45]}"
            f" <-> {text_b[:45]}"
        )

    print("\nBenchmark completed.")

    return {
        "model": model_name,
        "load_time": load_time,
        "encode_time": encode_time,
        "embedding_dimension": embeddings.shape[1],
    }


def test_embedding_models():

    results = []

    for model_name, model_path in MODELS.items():

        result = benchmark_model(
            model_name,
            model_path
        )

        results.append(result)

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("EMBEDDING MODEL BENCHMARK SUMMARY")
    print("=" * 70)

    for result in results:

        print(
            f"{result['model']}"
        )

        print(
            f"  Load time       : "
            f"{result['load_time']:.2f}s"
        )

        print(
            f"  Encode time     : "
            f"{result['encode_time']:.2f}s"
        )

        print(
            f"  Embedding dim   : "
            f"{result['embedding_dimension']}"
        )

        print("-" * 70)

    assert len(results) == len(MODELS)