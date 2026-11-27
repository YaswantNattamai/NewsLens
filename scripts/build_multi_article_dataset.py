"""Materialize frozen, reviewed synthesis splits from the Colab data package."""
import argparse
import json
from pathlib import Path
from colab.experiment import load_records


def build_dataset(data_dir, output_dir, review_csv=None):
    records = {split: load_records(data_dir, "synthesis", split, review_csv)
               for split in ("train", "validation", "test")}
    event_sets = [set(r["id"] for r in rows) for rows in records.values()]
    if any(a & b for index, a in enumerate(event_sets) for b in event_sets[index + 1:]):
        raise ValueError("Event leakage between splits")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in records.items():
        (output_dir / f"{split}.jsonl").write_text("\n".join(json.dumps({
            "event_id": r["event_id"], "articles": r["articles"], "target_text": r["target"],
            "target_origin": r["target_origin"], "source_hash": r["source_hash"]}, ensure_ascii=False)
            for r in rows) + "\n", encoding="utf-8")
    counts = {split: len(rows) for split, rows in records.items()}
    (output_dir / "dataset_stats.json").write_text(json.dumps(counts, indent=2))
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Extracted Colab data ZIP")
    parser.add_argument("--review-csv", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("data/multi_news_synthesis"))
    args = parser.parse_args()
    print(build_dataset(args.data_dir, args.output_dir, args.review_csv))
