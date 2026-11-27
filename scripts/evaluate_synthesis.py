"""Explicit local-artifact evaluation with cache bypass. Prefer Colab final-test notebook."""
import argparse
import csv
import json
from pathlib import Path
from rewriting.synthesize import synthesize_neutral_report
from colab.experiment import score_predictions


def evaluate_synthesis(test_file, output_csv, model_dir, limit=None):
    records = [json.loads(line) for line in Path(test_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is not None:
        records = records[:limit]
    if not records:
        raise ValueError("No evaluation examples")
    rows = []
    for record in records:
        if "articles" not in record:
            raise ValueError("Rebuild dataset with reviewed article records; implicit corpus reload is disabled")
        result = synthesize_neutral_report(record["articles"], event_id=record["event_id"],
                                           model_dir=model_dir, use_cache=False)
        if result["method"] != "local_model":
            raise RuntimeError(result.get("message") or "Local model did not generate a prediction")
        rows.append({"id": record["event_id"], "target": record["target_text"],
                     "prediction": result["report"], "input_evidence": result["coverage"]["evidence"],
                     "method": result["method"], "artifact_id": result["artifact_id"]})
    metrics = score_predictions(rows)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    output_csv.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-file", type=Path, default=Path("data/multi_news_synthesis/test.jsonl"))
    parser.add_argument("--output-csv", type=Path, default=Path("data/multi_news_synthesis/local_evaluation.csv"))
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(evaluate_synthesis(args.test_file, args.output_csv, args.model_dir, args.limit))
