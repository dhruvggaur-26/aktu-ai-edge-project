
import json
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr.encoding != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.nlp.pipeline import process_record


def main():
    # Load an actual government scheme record from the dataset.
    input_path = Path("data/final/government_data_tokenized.jsonl")
    target_id = "Gov_001"

    if not input_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {input_path}"
        )

    record = None

    with input_path.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc

            if item.get("ID") == target_id:
                record = item
                break

    if record is None:
        raise ValueError(
            f"Record {target_id} was not found in {input_path}"
        )

    print("=" * 75)
    print("              SENTIEDGE AI — MODULE 2 LIVE DEMO")
    print("                 AI ANALYTICS ENGINE")
    print("=" * 75)

    print("\n[1] INPUT GOVERNMENT TEXT")
    print("-" * 75)
    print("Record ID:", record.get("ID"))
    print("Title:", record.get("Title"))
    print("Source:", record.get("Source"))
    print("Language:", record.get("Detected_Language"))
    print("Text:", record.get("Text"))

    print("\n[2] RUNNING NLP PIPELINE")
    print("-" * 75)

    start_time = time.perf_counter()

    output = process_record(record)

    elapsed_seconds = time.perf_counter() - start_time
    results = output.get("nlp_results", {})
    errors = results.get("errors", {})

    print(f"Pipeline execution time: {elapsed_seconds:.2f} seconds")
    print("Detected language:", results.get("language", "N/A"))
    print("Pipeline status:", results.get("status", "N/A"))

    # Display each NLP module's result.
    modules = [
        ("[3] NAMED ENTITY RECOGNITION (NER)", "ner"),
        ("[4] CONCEPT DISCOVERY", "concepts"),
        ("[5] KEYWORD EXTRACTION", "keywords"),
        ("[6] KEYPHRASE EXTRACTION", "keyphrases"),
        ("[7] SENTIMENT ANALYSIS", "sentiment"),
        ("[8] SEMANTIC RELATIONSHIP EXTRACTION", "semantic"),
    ]

    for heading, module_name in modules:
        print(f"\n{heading}")
        print("-" * 75)
        print(
            json.dumps(
                results.get(module_name),
                ensure_ascii=False,
                indent=2,
            )
        )

    print("\n[9] MODULE ERRORS")
    print("-" * 75)

    if errors:
        print(json.dumps(errors, ensure_ascii=False, indent=2))
    else:
        print("No module errors reported.")

    # Save the complete structured output.
    output_dir = Path("reports")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "module2_demo_output.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)
        file.write("\n")

    # Summarize module execution.
    module_names = [name for _, name in modules]

    successful = [
        name for name in module_names
        if name in results
        and results[name] is not None
        and name not in errors
    ]

    failed = [
        name for name in module_names
        if name not in results
        or results[name] is None
        or name in errors
    ]

    print("\n[10] DEMO SUMMARY")
    print("-" * 75)
    print("Modules:", ", ".join(module_names))
    print(f"Successful modules: {len(successful)}/{len(module_names)}")
    print("Successful:", ", ".join(successful) if successful else "None")
    print("Failed:", ", ".join(failed) if failed else "None")
    print("Pipeline status:", results.get("status", "N/A"))
    print(f"Total execution time: {elapsed_seconds:.2f} seconds")
    print(f"Full output saved to: {output_path}")
    print("=" * 75)


if __name__ == "__main__":
    main()
