"""Load exported seq2seq artifacts without a proprietary generation fallback."""
import json
from pathlib import Path
from threading import RLock
from rewriting.contracts import PROMPT_VERSION, digest

_models = {}
MODEL_LOCK = RLock()


def artifact_metadata(model_dir, task):
    path = Path(model_dir).resolve()
    config_path = path / "newslens_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Install an exported Colab {task} artifact in {path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("task") != task or config.get("prompt_version") != PROMPT_VERSION:
        raise ValueError("Artifact task/prompt version does not match the application")
    for key in ("max_input_tokens", "max_new_tokens", "num_beams"):
        if not isinstance(config.get(key), int) or config[key] < 1:
            raise ValueError(f"Invalid artifact setting: {key}")
    if config.get("format") not in ("merged", "adapter"):
        raise ValueError("Artifact format must be merged or adapter")
    weights = sorted([*path.glob("*.safetensors"), *path.glob("pytorch_model*.bin")])
    if not weights:
        raise FileNotFoundError("Artifact contains no model weights")
    identity = digest({"path": str(path), "config": config,
                       "files": [(p.name, p.stat().st_size, p.stat().st_mtime_ns)
                                 for p in sorted(path.iterdir()) if p.is_file()]})
    return path, config, identity


def load_local_model(model_dir, task):
    path, config, identity = artifact_metadata(model_dir, task)
    with MODEL_LOCK:
        if identity in _models:
            return (*_models[identity], config, identity)
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        if config["format"] == "adapter":
            from peft import PeftConfig, PeftModel
            peft_config = PeftConfig.from_pretrained(path, local_files_only=True)
            # Adapter base must already be cached or supplied as a local directory.
            base = AutoModelForSeq2SeqLM.from_pretrained(
                peft_config.base_model_name_or_path, revision=config.get("base_revision"),
                local_files_only=True)
            model = PeftModel.from_pretrained(base, path, local_files_only=True)
        else:
            model = AutoModelForSeq2SeqLM.from_pretrained(path, local_files_only=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device).eval()
        # Keep one artifact per task in memory when switching configurations.
        for key in list(_models):
            if _models[key][2] == task:
                del _models[key]
        _models[identity] = (tokenizer, model, task)
        return tokenizer, model, task, config, identity


def generate_text(tokenizer, model, prompts, config):
    import torch
    if any(len(tokenizer.encode(p, add_special_tokens=True)) > config["max_input_tokens"] for p in prompts):
        raise ValueError("Input exceeds trained context budget; generation was not silently truncated")
    with MODEL_LOCK, torch.inference_mode():
        inputs = tokenizer(prompts, padding=True, truncation=False, return_tensors="pt")
        inputs = inputs.to(next(model.parameters()).device)
        outputs = model.generate(**inputs, max_new_tokens=config["max_new_tokens"],
                                 num_beams=config["num_beams"], do_sample=False)
        texts = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    if any(not text.strip() for text in texts):
        raise RuntimeError("Local model returned empty text")
    return [text.strip() for text in texts]
