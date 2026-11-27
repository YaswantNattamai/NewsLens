"""Tokenizer-only data audit. Never load model weights or execute notebooks."""
import argparse
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rewriting.contracts import rewrite_prompt, synthesis_prompt


def audit(allow_download=False):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base", local_files_only=not allow_download)
    # Input budget is validated explicitly below; suppress advisory model_max_length warnings.
    tokenizer.model_max_length = 10**9
    report = {"kind": "tokenizer_only_no_model_weights", "tokenizer": "google/flan-t5-base", "wnc": {}}
    with zipfile.ZipFile(ROOT / "artifacts/colab/newslens_colab_data.zip") as archive:
        for split in ("train", "validation", "test"):
            records = [json.loads(line) for line in archive.read(f"wnc/{split}.jsonl").splitlines()]
            inputs = [len(ids) for ids in tokenizer([rewrite_prompt(r["source"]) for r in records], truncation=False)["input_ids"]]
            targets = [len(ids) for ids in tokenizer(text_target=[r["target"] for r in records], truncation=False)["input_ids"]]
            report["wnc"][split] = {"examples": len(records), "inputs_over_256": sum(n > 256 for n in inputs),
                "targets_over_128": sum(n > 128 for n in targets),
                "loss_examples_in_budget": sum(a <= 256 and b <= 128 for a, b in zip(inputs, targets)),
                "max_input_tokens": max(inputs), "max_target_tokens": max(targets)}
            assert report["wnc"][split]["loss_examples_in_budget"] > 0
            print(split, report["wnc"][split], flush=True)
        events = [json.loads(line) for line in archive.read("basil/events.jsonl").splitlines()]
        failures, lengths = [], []
        for event in events:
            try:
                _, coverage = synthesis_prompt(event["articles"], tokenizer, 1024)
                assert coverage["input_tokens"] <= 1024
                assert all(row["selected_sentences"] > 0 for row in coverage["sources"])
                lengths.append(coverage["input_tokens"])
            except Exception as exc:
                failures.append({"event_id": event["event_id"], "error": str(exc)})
        report["basil"] = {"events": len(events), "successful_prompts": len(lengths),
                           "failures": failures, "max_prompt_tokens": max(lengths, default=0)}
    destination = ROOT / "artifacts/colab/data_audit.json"
    destination.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["basil"], indent=2))
    if failures:
        raise RuntimeError("Some BASIL events cannot fit the source-balanced prompt")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-download", action="store_true", help="Download only tokenizer files if not cached")
    audit(parser.parse_args().allow_download)
