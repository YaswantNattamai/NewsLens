"""
Rewriting evaluation script.

Evaluates the neutral rewriting module across a 2x2 matrix:
- Test Sets:
    1. Gold standard: WNC Wikipedia neutral edits (data/wnc/test.jsonl)
    2. Silver standard: BASIL synthetic pairs (data/basil_synthetic/pairs.jsonl)
- Systems:
    1. Flan-T5 LoRA (fine-tuned rewriting adapter)
    2. Gemini Zero-shot baseline (sentence-level zero-shot prompt)

Metrics computed:
1. Generation quality: SacreBLEU and ROUGE-L between rewritten sentences and reference targets.
2. Bias neutralization rate: Fraction of sentences flagged as biased by the
   NewsLens bias classifier before vs. after rewriting (if BIAS_MODEL_DIR is set).

Run:
    python -m scripts.evaluate_rewriting
    python -m scripts.evaluate_rewriting --limit-pairs 50
    python -m scripts.evaluate_rewriting --systems flant5_lora gemini_zeroshot
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from dotenv import load_dotenv
import requests

load_dotenv()

GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
CANDIDATE_MODELS = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-flash-latest"]

SENTENCE_SYSTEM_PROMPT = (
    "You are an objective news editor. Rewrite the following sentence to remove bias, "
    "loaded language, and subjective framing while preserving all factual content. "
    "Output ONLY the rewritten sentence, with no introductory text, quotation marks, or meta-comments."
)


def rewrite_sentence_gemini(
    sentence: str,
    api_key: str | None = None,
    models: list[str] | None = None,
) -> str:
    """Zero-shot sentence rewrite using Gemini with exponential backoff and model failover."""
    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("GEMINI_API_KEY is not set.")

    if not sentence or not sentence.strip():
        return ""

    model_list = models or CANDIDATE_MODELS
    for attempt in range(4):
        model = model_list[attempt % len(model_list)]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": f"{SENTENCE_SYSTEM_PROMPT}\n\nSentence: {sentence.strip()}"}
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.2,
            },
        }

        try:
            resp = requests.post(url, json=payload, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts:
                        return parts[0].get("text", "").strip()
                return sentence
            elif resp.status_code in (429, 503):
                time.sleep(2 * (attempt + 1))
                continue
            else:
                time.sleep(2)
        except requests.RequestException:
            time.sleep(2)

    return sentence  # fallback to original if API fails


def rewrite_batch_gemini(sentences: list[str], delay_sec: float = 0.5) -> list[str]:
    """Generates zero-shot neutral rewrites for a list of sentences via Gemini."""
    results = []
    print(f"Generating Gemini zero-shot rewrites for {len(sentences)} sentences...")
    for i, sent in enumerate(sentences):
        res = rewrite_sentence_gemini(sent)
        results.append(res)
        if (i + 1) % 10 == 0 or (i + 1) == len(sentences):
            print(f"  [Gemini Zero-shot] {i + 1}/{len(sentences)} completed", flush=True)
        if delay_sec > 0:
            time.sleep(delay_sec)
    return results


def load_pairs(filepath: Path, limit: int | None = None) -> list[dict]:
    """Loads source-target pairs from a JSONL file."""
    if not filepath.exists():
        return []
    pairs = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    obj = json.loads(line)
                    if "source" in obj and "target" in obj:
                        pairs.append(obj)
                except json.JSONDecodeError:
                    continue
    if limit:
        pairs = pairs[:limit]
    return pairs


def evaluate_system_on_dataset(
    system_name: str,
    test_set_name: str,
    pairs: list[dict],
    adapter_dir: str,
    batch_size: int = 8,
) -> dict:
    """Evaluates one system on one test set and returns metrics + per-item rows."""
    import sacrebleu
    from rouge_score import rouge_scorer
    import numpy as np

    sources = [p["source"] for p in pairs]
    targets = [p["target"] for p in pairs]

    # Generate rewrites
    if system_name == "flant5_lora":
        from rewriting.rewrite import rewrite_batch
        rewritten = rewrite_batch(sources, adapter_dir=adapter_dir, batch_size=batch_size)
    elif system_name == "gemini_zeroshot":
        rewritten = rewrite_batch_gemini(sources)
    else:
        raise ValueError(f"Unknown system: {system_name}")

    # Compute BLEU & ROUGE
    bleu_res = sacrebleu.corpus_bleu(rewritten, [[t] for t in targets])
    corpus_bleu = bleu_res.score

    r_scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rouge_l_scores = [
        r_scorer.score(tgt, pred)["rougeL"].fmeasure for tgt, pred in zip(targets, rewritten)
    ]
    mean_rouge_l = float(np.mean(rouge_l_scores)) if rouge_l_scores else 0.0

    # Optional Bias Classifier Evaluation
    bias_model_dir = os.getenv("BIAS_MODEL_DIR")
    bias_before_list: list[bool | None] = [None] * len(sources)
    bias_after_list: list[bool | None] = [None] * len(rewritten)
    bias_available = False

    if bias_model_dir and os.path.isdir(bias_model_dir):
        try:
            from analysis.bias_classifier import predict_bias
            preds_before = predict_bias(sources, model_dir=bias_model_dir, batch_size=batch_size)
            preds_after = predict_bias(rewritten, model_dir=bias_model_dir, batch_size=batch_size)
            bias_before_list = [bool(p["biased"]) for p in preds_before]
            bias_after_list = [bool(p["biased"]) for p in preds_after]
            bias_available = True
        except Exception as e:
            print(f"Warning: Could not run bias classifier evaluation: {e}")

    # Per-item detail rows
    rows = []
    for s, t, r, rl, bb, ba in zip(sources, targets, rewritten, rouge_l_scores, bias_before_list, bias_after_list):
        rows.append({
            "test_set": test_set_name,
            "system": system_name,
            "source": s,
            "target": t,
            "rewritten": r,
            "rouge_l": f"{rl:.4f}",
            "biased_before": bb if bb is not None else "",
            "biased_after": ba if ba is not None else "",
        })

    rate_before = (sum(1 for b in bias_before_list if b) / len(bias_before_list)) if bias_available else None
    rate_after = (sum(1 for b in bias_after_list if b) / len(bias_after_list)) if bias_available else None
    reduction = (rate_before - rate_after) if (rate_before is not None and rate_after is not None) else None

    return {
        "test_set": test_set_name,
        "system": system_name,
        "n_pairs": len(pairs),
        "bleu": corpus_bleu,
        "rouge_l": mean_rouge_l,
        "bias_before": rate_before,
        "bias_after": rate_after,
        "bias_reduction": reduction,
        "rows": rows,
    }


def evaluate(
    wnc_file: Path,
    basil_file: Path,
    adapter_dir: str,
    output_csv: Path,
    systems: list[str],
    limit_pairs: int | None = None,
    batch_size: int = 8,
):
    all_rows = []
    matrix_results: dict[str, dict[str, dict]] = {}

    # Check which datasets are available
    datasets: dict[str, list[dict]] = {}
    if wnc_file.exists():
        pairs = load_pairs(wnc_file, limit=limit_pairs)
        if pairs:
            datasets["wnc_gold"] = pairs
            print(f"Loaded {len(pairs)} pairs from WNC Gold: {wnc_file}")
    else:
        print(f"Notice: WNC gold file not found at {wnc_file}. Run `python -m ingestion.wnc_loader` to create it.")

    if basil_file.exists():
        pairs = load_pairs(basil_file, limit=limit_pairs)
        if pairs:
            datasets["basil_silver"] = pairs
            print(f"Loaded {len(pairs)} pairs from BASIL Silver: {basil_file}")
    else:
        print(f"Notice: BASIL silver pairs not found at {basil_file}. Run `python -m scripts.build_basil_synthetic_pairs` after neutralization.")

    if not datasets:
        print("ERROR: No test datasets available to evaluate. Exiting.", file=sys.stderr)
        return

    # Check adapter dir for flant5_lora
    active_systems = list(systems)
    if "flant5_lora" in active_systems and not os.path.isdir(adapter_dir):
        print(
            f"\nNotice: Adapter dir '{adapter_dir}' not found. "
            f"Flan-T5 LoRA requires trained checkpoint from Kaggle output. Skipping flant5_lora system for now."
        )
        active_systems.remove("flant5_lora")

    if not active_systems:
        print("ERROR: No requested evaluation systems are ready to run. Exiting.", file=sys.stderr)
        return

    print(f"\nEvaluating systems {active_systems} across datasets {list(datasets.keys())}...")

    for d_name, d_pairs in datasets.items():
        matrix_results[d_name] = {}
        for s_name in active_systems:
            print(f"\n--- Running {s_name} on {d_name} ({len(d_pairs)} pairs) ---")
            res = evaluate_system_on_dataset(
                system_name=s_name,
                test_set_name=d_name,
                pairs=d_pairs,
                adapter_dir=adapter_dir,
                batch_size=batch_size,
            )
            matrix_results[d_name][s_name] = res
            all_rows.extend(res["rows"])

    # Write output CSV
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "test_set",
                "system",
                "source",
                "target",
                "rewritten",
                "rouge_l",
                "biased_before",
                "biased_after",
            ],
        )
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nDetailed evaluation results saved to {output_csv}")

    # Print 2x2 Matrix Summary
    print("\n" + "=" * 80)
    print("REWRITING EVALUATION — 2x2 BENCHMARK MATRIX")
    print("=" * 80)
    header = f"{'System':<18} | {'Dataset':<14} | {'Pairs':<6} | {'BLEU':<6} | {'ROUGE-L':<8} | {'Bias Before':<12} | {'Bias After':<12} | {'Delta'}"
    print(header)
    print("-" * 80)

    for d_name, sys_dict in matrix_results.items():
        for s_name, res in sys_dict.items():
            bb_str = f"{res['bias_before']*100:.1f}%" if res["bias_before"] is not None else "N/A"
            ba_str = f"{res['bias_after']*100:.1f}%" if res["bias_after"] is not None else "N/A"
            red_str = f"{res['bias_reduction']*100:+.1f}%" if res["bias_reduction"] is not None else "N/A"
            print(
                f"{s_name:<18} | {d_name:<14} | {res['n_pairs']:<6} | {res['bleu']:<6.2f} | {res['rouge_l']:<8.4f} | {bb_str:<12} | {ba_str:<12} | {red_str}"
            )
    print("=" * 80 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Evaluate NewsLens bias rewriting module.")
    parser.add_argument(
        "--wnc-file",
        type=Path,
        default=Path("./data/wnc/test.jsonl"),
        help="Path to WNC test.jsonl (Gold)",
    )
    parser.add_argument(
        "--basil-file",
        type=Path,
        default=Path("./data/basil_synthetic/pairs.jsonl"),
        help="Path to BASIL pairs.jsonl (Silver)",
    )
    parser.add_argument(
        "--adapter-dir",
        type=str,
        default=os.getenv("REWRITE_MODEL_DIR", "./models/rewriter"),
        help="Directory containing trained LoRA adapter checkpoint",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("rewriting_evaluation.csv"),
        help="Output CSV path for per-sentence scores",
    )
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["flant5_lora", "gemini_zeroshot"],
        choices=["flant5_lora", "gemini_zeroshot"],
        help="Systems to evaluate",
    )
    parser.add_argument(
        "--limit-pairs",
        type=int,
        default=None,
        help="Limit number of test pairs per dataset",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Inference batch size",
    )
    args = parser.parse_args()

    evaluate(
        wnc_file=args.wnc_file,
        basil_file=args.basil_file,
        adapter_dir=args.adapter_dir,
        output_csv=args.output_csv,
        systems=args.systems,
        limit_pairs=args.limit_pairs,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
