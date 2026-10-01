"""
Synthetic Pair Extraction Script — Phase B.

Aligns original BASIL sentences with Gemini-neutralized sentences using strict
one-to-one cosine similarity matching (threshold >= 0.75).

Outputs:
  - data/basil_synthetic/pairs.jsonl
  - data/basil_synthetic/alignment_stats.json
  - data/basil_synthetic/sample_for_review.csv (20 random rows for Phase C review)
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

from ingestion.basil_loader import list_event_ids, load_event
from preprocessing.clean import to_sentences
from analysis.framing import align_pairs_strict


def build_synthetic_pairs(
    neutralized_dir: Path = Path("data/basil_neutralized"),
    output_dir: Path = Path("data/basil_synthetic"),
    threshold: float = 0.75,
    sample_size: int = 20,
    seed: int = 42,
) -> dict:
    if not neutralized_dir.exists():
        raise FileNotFoundError(
            f"Neutralized directory '{neutralized_dir}' not found. "
            f"Run `python -m ingestion.gemini_neutralize` first to generate neutral articles."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    event_ids = list_event_ids()

    all_pairs = []
    agg_stats = {
        "total_a": 0,
        "total_b": 0,
        "matched": 0,
        "dropped_a": 0,
        "dropped_b": 0,
    }

    print(f"Aligning sentences across {len(event_ids)} BASIL events (threshold={threshold})...\n")

    for e_idx, eid in enumerate(event_ids, 1):
        articles = load_event(eid)
        for art in articles:
            neut_file = neutralized_dir / eid / f"{art.source}.txt"
            if not neut_file.exists():
                print(f"[Warning] Missing neutralized text: {neut_file}. Skipping.")
                continue

            with open(neut_file, "r", encoding="utf-8") as f:
                neut_text = f.read()

            orig_sents = to_sentences(art.raw_text)
            neut_sents = to_sentences(neut_text)

            alignment = align_pairs_strict(orig_sents, neut_sents, threshold=threshold)
            stats = alignment["stats"]

            agg_stats["total_a"] += stats["total_a"]
            agg_stats["total_b"] += stats["total_b"]
            agg_stats["matched"] += stats["matched"]
            agg_stats["dropped_a"] += stats["dropped_a"]
            agg_stats["dropped_b"] += stats["dropped_b"]

            for p in alignment["pairs"]:
                all_pairs.append({
                    "event_id": eid,
                    "source": art.source,
                    "original_sentence": p["sentence_a"],
                    "neutral_sentence": p["sentence_b"],
                    "similarity": p["similarity"],
                })

        if e_idx % 10 == 0 or e_idx == len(event_ids):
            running_rate = (agg_stats["matched"] / agg_stats["total_a"] * 100) if agg_stats["total_a"] else 0.0
            print(
                f"[{e_idx}/{len(event_ids)} events] "
                f"Total Original: {agg_stats['total_a']} | "
                f"Matched: {agg_stats['matched']} ({running_rate:.1f}%) | "
                f"Dropped: {agg_stats['dropped_a']}"
            )

    # 1. Write pairs.jsonl
    pairs_file = output_dir / "pairs.jsonl"
    with open(pairs_file, "w", encoding="utf-8") as f:
        for p in all_pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"\nWrote {len(all_pairs)} aligned pairs to {pairs_file}")

    # 2. Write alignment_stats.json
    match_rate = (agg_stats["matched"] / agg_stats["total_a"]) if agg_stats["total_a"] else 0.0
    summary = {
        "events_processed": len(event_ids),
        "total_original_sentences": agg_stats["total_a"],
        "total_neutralized_sentences": agg_stats["total_b"],
        "realized_matched_pairs": agg_stats["matched"],
        "dropped_original": agg_stats["dropped_a"],
        "dropped_neutralized": agg_stats["dropped_b"],
        "realized_match_rate": round(match_rate, 4),
        "threshold": threshold,
    }
    stats_file = output_dir / "alignment_stats.json"
    with open(stats_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote alignment statistics to {stats_file}")

    # 3. Write sample_for_review.csv (Phase C human spot-check gate)
    sample_file = output_dir / "sample_for_review.csv"
    rng = random.Random(seed)
    sample_rows = rng.sample(all_pairs, min(sample_size, len(all_pairs)))

    with open(sample_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["event_id", "source", "similarity", "original_sentence", "neutral_sentence"])
        for r in sample_rows:
            writer.writerow([
                r["event_id"],
                r["source"],
                r["similarity"],
                r["original_sentence"],
                r["neutral_sentence"],
            ])

    print(f"Wrote {len(sample_rows)} sample rows for manual spot-check to {sample_file}")

    print("\n" + "=" * 65)
    print("PHASE C MANUAL SPOT-CHECK GATE:")
    print(f"  Please inspect {sample_file} to verify alignment quality")
    print("  before proceeding to Phase D (rewriting evaluation).")
    print("=" * 65 + "\n")

    return summary


def main():
    parser = argparse.ArgumentParser(description="Extract strictly-aligned synthetic pairs from BASIL.")
    parser.add_argument(
        "--neutralized-dir",
        type=Path,
        default=Path("data/basil_neutralized"),
        help="Directory containing Gemini-neutralized text files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/basil_synthetic"),
        help="Directory to save pairs.jsonl and stats",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.75,
        help="Minimum cosine similarity for one-to-one alignment",
    )
    args = parser.parse_args()

    build_synthetic_pairs(
        neutralized_dir=args.neutralized_dir,
        output_dir=args.output_dir,
        threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
