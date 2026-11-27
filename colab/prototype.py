"""Export a pretrained report prototype on Colab without training or target data."""
import gc
import importlib.metadata
import json
from pathlib import Path
import time

from rewriting.contracts import PROMPT_VERSION, synthesis_prompt


def export_prototype(data_dir, run_dir):
    import torch
    from huggingface_hub import model_info
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    from colab.experiment import read_jsonl
    if not torch.cuda.is_available():
        raise RuntimeError("Use a Colab GPU runtime for the prototype export")
    run_dir = Path(run_dir)
    deployment = run_dir / "deployment"
    staging = run_dir / "deployment_pending"
    if deployment.exists():
        raise FileExistsError("Prototype deployment already exists. Download it using the export cell.")
    run_dir.mkdir(parents=True, exist_ok=True)
    base_model = "google/flan-t5-base"
    revision_file = Path(data_dir) / "base_revision.json"
    if revision_file.exists():
        revision = json.loads(revision_file.read_text())
        if revision["model"] != base_model:
            raise ValueError("Base model revision manifest belongs to another model")
    else:
        revision = {"model": base_model, "revision": model_info(base_model).sha}
        revision_file.write_text(json.dumps(revision, indent=2))
    tokenizer = AutoTokenizer.from_pretrained(base_model, revision=revision["revision"])
    model = AutoModelForSeq2SeqLM.from_pretrained(base_model, revision=revision["revision"]).to("cuda").eval()
    config = {"task": "synthesis", "experiment_id": "synthesis_prototype_base",
              "base_model": base_model, "base_revision": revision["revision"],
              "format": "merged", "prompt_version": PROMPT_VERSION, "trained": False,
              "prototype": True, "max_input_tokens": 1024, "max_new_tokens": 256, "num_beams": 4}
    # Use a training-partition event for the demo. Do not consume held-out labels.
    events = read_jsonl(Path(data_dir) / "basil/events.jsonl")
    event = next(row for row in events if row["split"] == "train")
    prompt, coverage = synthesis_prompt(event["articles"], tokenizer, config["max_input_tokens"])
    inputs = tokenizer(prompt, return_tensors="pt", truncation=False).to("cuda")
    before = time.perf_counter()
    with torch.inference_mode():
        expected = model.generate(**inputs, max_new_tokens=256, num_beams=4, do_sample=False).cpu()
    report = tokenizer.decode(expected[0], skip_special_tokens=True).strip()
    if not report:
        raise RuntimeError("Prototype returned an empty report")
    model.save_pretrained(staging, safe_serialization=True)
    tokenizer.save_pretrained(staging)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    reloaded = AutoModelForSeq2SeqLM.from_pretrained(staging, local_files_only=True).to("cuda").eval()
    with torch.inference_mode():
        actual = reloaded.generate(**inputs, max_new_tokens=256, num_beams=4, do_sample=False).cpu()
    if not torch.equal(expected, actual):
        raise RuntimeError("Export reload changed prototype output")
    # Mark the artifact installable only after the reload probe succeeds.
    (staging / "newslens_config.json").write_text(json.dumps(config, indent=2))
    metadata = {"purpose": "prototype_only_not_a_finetuned_research_result", "config": config,
                "event_id": event["event_id"], "report": report, "coverage": coverage,
                "elapsed_seconds": time.perf_counter() - before, "export_probe_verified": True,
                "packages": {p: importlib.metadata.version(p) for p in ["torch", "transformers"]}}
    (run_dir / "prototype_demo.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    staging.rename(deployment)
    print("PRETRAINED BASELINE PROTOTYPE — no fine-tuning performed.")
    print("Event:", event["event_id"])
    print(report)
    print("Export verified:", deployment)
    return metadata
