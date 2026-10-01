"""
Evaluation Script for Multi-Document Bias-Neutral News Synthesis.

Evaluates synthesized neutral reports against reference test reports across:
1. Generation quality: SacreBLEU, ROUGE-1, ROUGE-2, and ROUGE-L
2. Compression / length ratio relative to the combined input text
3. System comparison: Fine-tuned local model vs. Gemini zero-shot baseline

Run:
    python -m scripts.evaluate_synthesis
    python -m scripts.evaluate_synthesis --system gemini_zeroshot --limit 10
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
import numpy as np
from rouge_score import rouge_scorer
import sacrebleu

from rewriting.synthesize import synthesize_neutral_report


def evaluate_synthesis(
    test_file: Path = Path("data/multi_news_synthesis/test.jsonl"),
    output_csv: Path = Path("data/multi_news_synthesis/synthesis_evaluation.csv"),
    system: str = "auto",
    limit: int | None = None,
):
    if not test_file.exists():
        print(
            f"ERROR: Test dataset '{test_file}' not found.\n"
            f"Run `python -m scripts.build_multi_article_dataset` first to generate it.",
            file=sys.stderr,
        )
        sys.exit(1)

    records = []
    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    if limit:
        records = records[:limit]

    print(f"Loaded {len(records)} test events from {test_file}.")
    print(f"Evaluating system: {system}...")

    r_scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    rows = []
    r1_list, r2_list, rl_list = [], [], []
    generated_reports = []
    target_reports = []

    for idx, rec in enumerate(records, 1):
        eid = rec["event_id"]
        target = rec["target_text"]
        input_text = rec["input_text"]

        print(f"[{idx}/{len(records)}] Generating neutral synthesis for event {eid}...", end="", flush=True)

        if system == "gemini_zeroshot":
            from ingestion.gemini_neutralize import synthesize_event_report
            from ingestion.basil_loader import load_event
            articles = load_event(eid)
            pred = synthesize_event_report(articles)
        else:
            from ingestion.basil_loader import load_event
            articles = load_event(eid)
            res = synthesize_neutral_report(articles, event_id=eid)
            pred = res.get("report", "")

        generated_reports.append(pred)
        target_reports.append(target)

        # ROUGE
        scores = r_scorer.score(target, pred)
        r1 = scores["rouge1"].fmeasure
        r2 = scores["rouge2"].fmeasure
        rl = scores["rougeL"].fmeasure

        r1_list.append(r1)
        r2_list.append(r2)
        rl_list.append(rl)

        rows.append({
            "event_id": eid,
            "system": system,
            "rouge1": f"{r1:.4f}",
            "rouge2": f"{r2:.4f}",
            "rougeL": f"{rl:.4f}",
            "target_words": len(target.split()),
            "pred_words": len(pred.split()),
        })
        print(f" Done (ROUGE-L: {rl:.3f})")

    # SacreBLEU
    bleu = sacrebleu.corpus_bleu(generated_reports, [[t] for t in target_reports]).score

    # Save to CSV
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["event_id", "system", "rouge1", "rouge2", "rougeL", "target_words", "pred_words"])
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 70)
    print("MULTI-DOCUMENT BIAS-NEUTRAL SYNTHESIS EVALUATION SUMMARY")
    print("=" * 70)
    print(f"Events evaluated   : {len(records)}")
    print(f"Mean ROUGE-1 (F1)  : {np.mean(r1_list):.4f}")
    print(f"Mean ROUGE-2 (F1)  : {np.mean(r2_list):.4f}")
    print(f"Mean ROUGE-L (F1)  : {np.mean(rl_list):.4f}")
    print(f"Corpus SacreBLEU   : {bleu:.2f}")
    print(f"Detailed results   : {output_csv}")
    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate multi-document bias-neutral news synthesis."
    )
    parser.add_argument(
        "--test-file",
        type=Path,
        default=Path("data/multi_news_synthesis/test.jsonl"),
        help="Path to test.jsonl",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("data/multi_news_synthesis/synthesis_evaluation.csv"),
        help="Path to save evaluation CSV",
    )
    parser.add_argument(
        "--system",
        type=str,
        default="auto",
        choices=["auto", "gemini_zeroshot"],
        help="System to evaluate",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of test events",
    )
    args = parser.parse_args()

    evaluate_synthesis(
        test_file=args.test_file,
        output_csv=args.output_csv,
        system=args.system,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
