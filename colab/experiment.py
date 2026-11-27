"""Shared Colab experiment runner. Imported by generated notebooks; never auto-runs."""
import csv
import hashlib
import json
from pathlib import Path
import platform
import random
import re
import time

from rewriting.contracts import PROMPT_VERSION, digest, preservation_flags, rewrite_prompt, synthesis_prompt


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_records(data_dir, task, split, review_csv=None):
    data_dir = Path(data_dir)
    if task == "rewriting":
        return read_jsonl(data_dir / f"wnc/{split}.jsonl")
    all_events = read_jsonl(data_dir / "basil/events.jsonl")
    if len({r["event_id"] for r in all_events}) != len(all_events):
        raise ValueError("Duplicate event IDs in source data")
    if any(r["split"] not in {"train", "validation", "test"} for r in all_events):
        raise ValueError("Invalid event split")
    if any(r["source_hash"] != digest(r["articles"]) for r in all_events):
        raise ValueError("Source article content changed since data packaging")
    events = [r for r in all_events if r["split"] == split]
    if not events:
        raise ValueError(f"No source events for {split}")
    with open(review_csv or data_dir / "basil/review.csv", encoding="utf-8-sig", newline="") as stream:
        review_rows = list(csv.DictReader(stream))
    if len({r["event_id"] for r in review_rows}) != len(review_rows):
        raise ValueError("Duplicate event IDs in review CSV")
    reviews = {r["event_id"]: r for r in review_rows}
    accepted = []
    for row in events:
        target = reviews.get(row["event_id"], {})
        if target.get("reviewed", "").strip().lower() != "true":
            continue
        if target.get("source_hash") != row["source_hash"]:
            raise ValueError("Reviewed report does not match packaged source hash")
        if not target.get("reviewer", "").strip() or not target.get("target_text", "").strip():
            raise ValueError("Reviewed targets require nonempty text and reviewer")
        accepted.append(dict(row, target=target["target_text"].strip(), id=row["event_id"],
                             target_origin=target.get("target_origin", "unknown")))
    if len(accepted) != len(events):
        raise ValueError(f"{split}: {len(accepted)}/{len(events)} reviewed targets. Complete review.csv "
                         "before comparing synthesis configurations on the frozen full split.")
    return accepted


def score_predictions(rows):
    from rouge_score import rouge_scorer
    import sacrebleu
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    totals = {k: [] for k in ("rouge1", "rouge2", "rougeL")}
    for row in rows:
        score = scorer.score(row["target"], row["prediction"])
        for key in totals:
            totals[key].append(score[key].fmeasure)
        row.update({k: score[k].fmeasure for k in totals})
        row["preservation_flags"] = preservation_flags(row["input_evidence"], row["prediction"])
    return {**{k: sum(v) / len(v) for k, v in totals.items()},
            "sacrebleu": sacrebleu.corpus_bleu([r["prediction"] for r in rows],
                                               [[r["target"] for r in rows]]).score,
            "examples": len(rows)}


def run(config, data_dir, run_dir, *, review_csv=None, evaluate_test=False,
        resume_from_checkpoint=None):
    import gc
    import importlib.metadata
    import numpy as np
    import torch
    from datasets import Dataset
    from huggingface_hub import model_info
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq,
                              EarlyStoppingCallback, Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed)
    if not torch.cuda.is_available():
        raise RuntimeError("Use a Colab GPU runtime. This runner intentionally refuses CPU training/inference.")
    config = dict(config)
    task = config["task"]
    # Fail on unreviewed/malformed data before any base-model download or GPU load.
    split_rows = {s: load_records(data_dir, task, s, review_csv) for s in ["train", "validation"]}
    if any(not rows for rows in split_rows.values()):
        raise ValueError("Training and validation splits must be nonempty")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(config["seed"])
    # Resolve main once and persist the immutable base revision. Reuse it in ALL runs.
    revision_file = Path(data_dir) / "base_revision.json"
    if revision_file.exists():
        revision = json.loads(revision_file.read_text())
        if revision["model"] != config["base_model"]:
            raise ValueError("Base model differs from frozen revision manifest")
    else:
        revision = {"model": config["base_model"], "revision": model_info(config["base_model"]).sha}
        revision_file.write_text(json.dumps(revision, indent=2))
    config["base_revision"] = revision["revision"]
    tokenizer = AutoTokenizer.from_pretrained(config["base_model"], revision=config["base_revision"])
    model = AutoModelForSeq2SeqLM.from_pretrained(config["base_model"], revision=config["base_revision"])
    model.config.use_cache = False
    model.to("cuda")
    # Frozen data signatures prohibit accidental comparison of different reviewed targets.
    data_hash = digest(split_rows)
    signature = Path(data_dir) / f"{task}_data_signature.json"
    if signature.exists() and json.loads(signature.read_text())["hash"] != data_hash:
        raise ValueError("Data changed between configurations. Start a new research suite and rerun all configs.")
    signature.write_text(json.dumps({"hash": data_hash}, indent=2))

    def make_prompt(row):
        if task == "rewriting":
            return rewrite_prompt(row["source"]), {"evidence": row["source"]}
        return synthesis_prompt(row["articles"], tokenizer, config["max_input_tokens"])

    def encode(rows):
        encoded, skipped = [], 0
        for row in rows:
            prompt, _ = make_prompt(row)
            inputs = tokenizer(prompt, truncation=False)
            labels = tokenizer(text_target=row["target"], truncation=False)["input_ids"]
            if len(inputs["input_ids"]) > config["max_input_tokens"] or len(labels) > config["max_new_tokens"]:
                skipped += 1
                continue
            encoded.append(dict(inputs, labels=labels))
        if not encoded:
            raise ValueError("All examples exceed token limits")
        return Dataset.from_list(encoded), skipped

    encoded = {s: encode(rows) for s, rows in split_rows.items()}
    if task == "synthesis" and encoded["validation"][1]:
        raise ValueError("Validation targets/inputs exceed limits. Set common limits before running all configs.")
    if encoded["validation"][1]:
        print(f"Validation loss excludes {encoded['validation'][1]} overlong examples; "
              "generation metrics still include the full validation split and count input failures.")
    if config["rank"]:
        model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM,
                    r=config["rank"], lora_alpha=config["rank"] * 2, lora_dropout=0.05,
                    target_modules=["q", "v"], bias="none"))
        model.print_trainable_parameters()
        # Required for gradients through frozen embeddings with checkpointing.
        model.enable_input_require_grads()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) if config["rank"] else 0
    # GPU smoke check before a long run; never executed by notebook authoring/tests.
    smoke = DataCollatorForSeq2Seq(tokenizer, model=model)([encoded["train"][0][0]])
    smoke = {key: value.to("cuda") for key, value in smoke.items()}
    model.eval()
    with torch.no_grad():
        smoke_loss = model(**smoke).loss
    if not torch.isfinite(smoke_loss):
        raise RuntimeError("Non-finite smoke-test loss; do not start this training run")
    print("GPU smoke-test loss:", float(smoke_loss))
    del smoke, smoke_loss
    before = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    trainer = None
    if config["rank"]:
        args = Seq2SeqTrainingArguments(
            output_dir=str(run_dir / "checkpoints"), num_train_epochs=config["epochs"],
            learning_rate=config["learning_rate"], per_device_train_batch_size=config["batch_size"],
            per_device_eval_batch_size=config["batch_size"],
            gradient_accumulation_steps=config["gradient_accumulation_steps"],
            eval_strategy="epoch", save_strategy="epoch", logging_steps=25,
            save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss",
            greater_is_better=False, predict_with_generate=False,
            gradient_checkpointing=True, fp16=False, bf16=False,
            warmup_ratio=0.06, weight_decay=0.01, max_grad_norm=1.0,
            seed=config["seed"], data_seed=42, report_to="none", remove_unused_columns=True)
        trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=encoded["train"][0],
            eval_dataset=encoded["validation"][0], processing_class=tokenizer,
            data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100),
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
        trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        (run_dir / "training_history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
        model = trainer.model
    train_seconds = time.perf_counter() - before
    model.eval()
    model.config.use_cache = True
    if config["rank"]:
        adapter_path = run_dir / "adapter"
        model.save_pretrained(adapter_path, safe_serialization=True)
        tokenizer.save_pretrained(adapter_path)
    deployment = run_dir / "deployment"
    if config["rank"]:
        model = model.merge_and_unload()
    probe = {key: torch.tensor([value], device="cuda")
             for key, value in encoded["validation"][0][0].items() if key != "labels"}
    model.eval()
    with torch.inference_mode():
        expected_probe = model.generate(**probe, max_new_tokens=32, num_beams=4, do_sample=False).cpu()
    model.save_pretrained(deployment, safe_serialization=True)
    tokenizer.save_pretrained(deployment)
    artifact_config = {**config, "format": "merged", "prompt_version": PROMPT_VERSION,
                       "data_hash": data_hash, "trained": bool(config["rank"])}
    (deployment / "newslens_config.json").write_text(json.dumps(artifact_config, indent=2))
    if config["rank"]:
        (run_dir / "adapter/newslens_config.json").write_text(json.dumps(
            dict(artifact_config, format="adapter"), indent=2))
    # Verify serialized deployment reloads in Colab before export; free training objects.
    expected_parameters = sum(p.numel() for p in model.parameters())
    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()
    model = AutoModelForSeq2SeqLM.from_pretrained(deployment, local_files_only=True).to("cuda").eval()
    assert sum(p.numel() for p in model.parameters()) == expected_parameters
    with torch.inference_mode():
        reloaded_probe = model.generate(**probe, max_new_tokens=32, num_beams=4, do_sample=False).cpu()
    if not torch.equal(expected_probe, reloaded_probe):
        raise RuntimeError("Export reload changed the deterministic probe output")
    results = []
    for split in (["validation", "test"] if evaluate_test else ["validation"]):
        rows = load_records(data_dir, task, split, review_csv)
        predictions = []
        start = time.perf_counter()
        for row in rows:
            prompt, coverage = make_prompt(row)
            if len(tokenizer.encode(prompt)) > config["max_input_tokens"]:
                # Report failures rather than silently removing held-out examples.
                prediction, status = "", "overlong_input"
            else:
                batch = tokenizer(prompt, return_tensors="pt", truncation=False).to("cuda")
                with torch.inference_mode():
                    output = model.generate(**batch, max_new_tokens=config["max_new_tokens"],
                                            num_beams=config["num_beams"], do_sample=False)
                prediction = tokenizer.decode(output[0], skip_special_tokens=True).strip()
                status = "ok" if prediction else "empty_output"
            predictions.append({"id": row["id"], "target": row["target"], "prediction": prediction,
                                "input_evidence": coverage["evidence"], "coverage": coverage,
                                "status": status, "target_origin": row.get("target_origin", "WNC_edit")})
        metrics = score_predictions(predictions)
        metrics.update(failures=sum(r["status"] != "ok" for r in predictions),
                       generation_seconds=time.perf_counter() - start)
        (run_dir / f"{split}_predictions.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in predictions) + "\n", encoding="utf-8")
        results.append({"split": split, **metrics})
    metadata = {"config": config, "data_hash": data_hash, "trainable_parameters": trainable,
                "training_seconds": train_seconds, "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                "gpu": torch.cuda.get_device_name(), "python": platform.python_version(),
                "packages": {p: importlib.metadata.version(p) for p in
                             ["torch", "transformers", "peft", "datasets", "accelerate"]},
                "train_examples": len(encoded["train"][0]), "train_overlong_skipped": encoded["train"][1],
                "validation_loss_examples": len(encoded["validation"][0]),
                "validation_loss_overlong_skipped": encoded["validation"][1],
                "export_probe_verified": True, "results": results}
    (run_dir / "results.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))
    return metadata
