"""Enrich the existing 1,202 NLP records with sentiment and semantic relationships."""

import json
import sys
import time
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr.encoding != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.nlp.sentiment import analyze_sentiment
from src.nlp.semantic import extract_relationships

INPUT_FILE = Path("data/processed/government_data_nlp.jsonl")
OUTPUT_FILE = Path("data/processed/government_data_nlp_final.jsonl")
SUMMARY_FILE = Path("reports/pipeline_enriched_summary.json")


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    print("=" * 70)
    print("SentiEdge AI — Dataset Enrichment (Sentiment + Semantic Relations)")
    print("=" * 70)

    start_time = time.time()
    total = 0
    success = 0
    errors_count = 0
    failures = []

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)

    with INPUT_FILE.open("r", encoding="utf-8-sig") as infile, \
         OUTPUT_FILE.open("w", encoding="utf-8") as outfile:

        for line_num, line in enumerate(infile, start=1):
            if not line.strip():
                continue

            total += 1
            record = json.loads(line)
            nlp_res = record.get("nlp_results", {})

            text = record.get("Text", "")
            raw_lang = (
                nlp_res.get("language")
                or record.get("Detected_Language")
                or record.get("Language")
                or "en"
            )
            lang = raw_lang.strip().lower()

            ner_data = nlp_res.get("ner", {})

            # 1. Sentiment analysis
            try:
                sentiment_res = analyze_sentiment(text, lang)
                nlp_res["sentiment"] = sentiment_res
            except Exception as e:
                nlp_res["sentiment"] = None
                nlp_res.setdefault("errors", {})["sentiment"] = {
                    "type": type(e).__name__,
                    "message": str(e),
                }
                errors_count += 1
                failures.append({"line": line_num, "module": "sentiment", "error": str(e)})

            # 2. Semantic relationship extraction
            try:
                rel_res = extract_relationships(text, ner_data, lang)
                nlp_res["semantic"] = rel_res
            except Exception as e:
                nlp_res["semantic"] = None
                nlp_res.setdefault("errors", {})["semantic"] = {
                    "type": type(e).__name__,
                    "message": str(e),
                }
                errors_count += 1
                failures.append({"line": line_num, "module": "semantic", "error": str(e)})

            # Update overall status
            if nlp_res.get("errors"):
                nlp_res["status"] = "partial"
            else:
                nlp_res["status"] = "success"
                success += 1

            record["nlp_results"] = nlp_res
            outfile.write(json.dumps(record, ensure_ascii=False) + "\n")

            if total % 100 == 0:
                elapsed = time.time() - start_time
                print(f"Processed: {total}/1202 | Success: {success} | Elapsed: {elapsed:.1f}s", flush=True)

    elapsed_total = time.time() - start_time
    summary = {
        "input_file": str(INPUT_FILE),
        "output_file": str(OUTPUT_FILE),
        "total_records": total,
        "successful_records": success,
        "errors_count": errors_count,
        "failures": failures,
        "elapsed_seconds": round(elapsed_total, 2),
    }

    with SUMMARY_FILE.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("-" * 70)
    print(f"Enrichment Complete: {total} records processed in {elapsed_total:.2f}s")
    print(f"Full success: {success} records | Output: {OUTPUT_FILE}")
    print("=" * 70)


if __name__ == "__main__":
    main()
