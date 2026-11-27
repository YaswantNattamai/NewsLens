"""Compare completed runs and evaluate frozen exports without training."""
import csv
import json
from pathlib import Path
import random
import statistics
import time

from rewriting.contracts import digest, rewrite_prompt, synthesis_prompt
from colab.experiment import load_records, read_jsonl, score_predictions


def final_test(run_dir, data_dir, review_csv):
    import torch
    from rewriting.local_model import load_local_model, generate_text
    if not torch.cuda.is_available():
        raise RuntimeError("Final generation must run on a Colab GPU, not the laptop")
    run_dir = Path(run_dir)
    if (run_dir / "test_predictions.jsonl").exists():
        raise ValueError("Final test predictions already exist. Retain the original test run.")
    results_path = run_dir / "results.json"
    metadata = json.loads(results_path.read_text())
    config = metadata["config"]
    training_data = {s: load_records(data_dir, config["task"], s, review_csv)
                     for s in ["train", "validation"]}
    if digest(training_data) != metadata["data_hash"]:
        raise ValueError("Training/validation data changed since this checkpoint was trained")
    tokenizer, model, _, artifact, _ = load_local_model(run_dir / "deployment", config["task"])
    predictions = []
    before = time.perf_counter()
    records = load_records(data_dir, config["task"], "test", review_csv)
    for row in records:
        if config["task"] == "rewriting":
            prompt, coverage = rewrite_prompt(row["source"]), {"evidence": row["source"]}
        else:
            prompt, coverage = synthesis_prompt(row["articles"], tokenizer, config["max_input_tokens"])
        if len(tokenizer.encode(prompt)) > config["max_input_tokens"]:
            prediction, status = "", "overlong_input"
        else:
            prediction = generate_text(tokenizer, model, [prompt], artifact)[0]
            status = "ok"
        predictions.append({"id": row["id"], "target": row["target"], "prediction": prediction,
                            "input_evidence": coverage["evidence"], "coverage": coverage, "status": status})
    scores = score_predictions(predictions)
    scores.update(split="test", failures=sum(r["status"] != "ok" for r in predictions),
                  generation_seconds=time.perf_counter() - before, test_data_hash=digest(records))
    (run_dir / "test_predictions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in predictions) + "\n", encoding="utf-8")
    metadata["results"].append(scores)
    results_path.write_text(json.dumps(metadata, indent=2))
    print(scores)


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def compare_runs(runs_dir, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows, predictions, signatures = [], {}, {}
    blind, mapping = [], []
    for path in sorted(Path(runs_dir).glob("*/results.json")):
        run = json.loads(path.read_text())
        config = run["config"]
        task = config["task"]
        signature = (run["data_hash"], config["base_revision"], config["max_input_tokens"],
                     config["max_new_tokens"], config["num_beams"], config["learning_rate"],
                     config["epochs"], config["batch_size"], config["gradient_accumulation_steps"])
        if task in signatures and signatures[task] != signature:
            raise ValueError(f"Incompatible {task} runs: data/revision/context/decoding differ")
        signatures[task] = signature
        for score in run["results"]:
            rows.append({"run": path.parent.name, "task": task, "rank": config["rank"],
                         "seed": config["seed"], "data_hash": run["data_hash"],
                         "trainable_parameters": run["trainable_parameters"],
                         "training_seconds": run["training_seconds"],
                         "peak_gpu_bytes": run["peak_gpu_bytes"], **score})
            items = read_jsonl(path.parent / f"{score['split']}_predictions.jsonl")
            predictions[(task, score["split"], path.parent.name)] = {r["id"]: r for r in items}
            for item in items:
                label = digest([path.parent.name, score["split"], item["id"]])[:16]
                blind.append({"blind_id": label, "task": task, "split": score["split"],
                              "example_id": item["id"], "input_evidence": item["input_evidence"],
                              "generated_text": item["prediction"], "factual_support_1_to_5": "",
                              "attribution_1_to_5": "", "coverage_1_to_5": "",
                              "editorial_language_1_to_5": "", "critical_error": "", "notes": ""})
                mapping.append({"blind_id": label, "run": path.parent.name})
    random.Random(42).shuffle(blind)
    write_csv(output_dir / "metrics.csv", rows)
    write_csv(output_dir / "blind_review.csv", blind)
    write_csv(output_dir / "blind_review_key.csv", mapping)
    # Paired bootstrap over events for BASIL; sentences for WNC.
    intervals = []
    for (task, split, name), left in predictions.items():
        for (other_task, other_split, other_name), right in predictions.items():
            if (task, split) != (other_task, other_split) or name >= other_name:
                continue
            if set(left) != set(right) or any(
                (left[k]["target"], left[k]["input_evidence"]) !=
                (right[k]["target"], right[k]["input_evidence"]) for k in left):
                raise ValueError("Cannot pair runs with different held-out examples/references")
            differences = [left[k]["rougeL"] - right[k]["rougeL"] for k in sorted(left)]
            rng = random.Random(42)
            samples = sorted(statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(2000))
            intervals.append({"task": task, "split": split, "left": name, "right": other_name,
                              "delta_rougeL": statistics.mean(differences),
                              "paired_bootstrap_low95": samples[50], "paired_bootstrap_high95": samples[1949],
                              "unit": "event" if task == "synthesis" else "sentence"})
    write_csv(output_dir / "paired_comparisons.csv", intervals)
    if rows:
        import matplotlib.pyplot as plt
        for task, split in sorted({(r["task"], r["split"]) for r in rows}):
            selected = [r for r in rows if (r["task"], r["split"]) == (task, split)]
            figure, axes = plt.subplots(1, 2, figsize=(12, 5))
            for ax, metric in zip(axes, ["rougeL", "sacrebleu"]):
                ax.bar([r["run"] for r in selected], [r[metric] for r in selected])
                ax.tick_params(axis="x", labelrotation=35)
                ax.set_ylabel(metric)
                ax.set_title(f"{task}: {split}")
            figure.tight_layout()
            figure.savefig(output_dir / f"{task}_{split}_comparison.png", dpi=160)
            plt.close(figure)
    (output_dir / "interpretation.txt").write_text(
        "Use validation for selection; do not tune on final test. Similarity metrics are not factuality.\n"
        "Seed repeats have limited statistical power. Bootstrap intervals describe this test sample,\n"
        "not training-seed uncertainty. Keep the blind review key hidden from reviewers.\n")
    print(f"Wrote {len(rows)} result rows and {len(intervals)} paired comparisons to {output_dir}")
    return rows
