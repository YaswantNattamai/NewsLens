"""
Bias Rewriting Inference Module.

Loads a LoRA-adapted Flan-T5 model trained on the Wiki Neutrality Corpus (WNC)
and generates neutral rewrites of biased sentences.

Mirrors analysis/bias_classifier.py's load/cache/predict pattern:
- In-memory cache for loaded rewriters
- Clean FileNotFoundError on invalid directory
- Batch generation with beam search
- Backend-agnostic: does not directly inspect os.environ
"""
import os

_loaded_rewriters: dict = {}  # adapter_dir -> (tokenizer, model)


def load_rewriter(adapter_dir: str):
    """
    Loads a fine-tuned LoRA adapter checkpoint saved via model.save_pretrained(...).
    Uses google/flan-t5-base as the base model and applies PEFT adapter weights.
    Raises FileNotFoundError early with a helpful message if adapter_dir does not exist.
    """
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    from peft import PeftModel

    if adapter_dir in _loaded_rewriters:
        return _loaded_rewriters[adapter_dir]

    if not os.path.isdir(adapter_dir):
        raise FileNotFoundError(
            f"REWRITE_MODEL_DIR '{adapter_dir}' does not exist. Download the "
            f"`final/` LoRA adapter folder from the Kaggle notebook's output tab "
            f"and point REWRITE_MODEL_DIR at it (see README)."
        )

    # Tokenizer can be loaded from adapter directory if saved there, or fallback to base
    try:
        tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")

    base_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()

    _loaded_rewriters[adapter_dir] = (tokenizer, model)
    return tokenizer, model


def rewrite_sentence(sentence: str, adapter_dir: str) -> str:
    """Convenience single-sentence rewrite wrapper."""
    results = rewrite_batch([sentence], adapter_dir=adapter_dir, batch_size=1)
    return results[0] if results else sentence


def rewrite_batch(
    sentences: list[str],
    adapter_dir: str,
    batch_size: int = 8,
    num_beams: int = 4,
    max_new_tokens: int = 128,
) -> list[str]:
    """
    Batch-rewrites a list of biased sentences into neutral phrasing.
    Prepends the 'neutralize: ' task prefix used during training.
    """
    import torch

    if not sentences:
        return []

    tokenizer, model = load_rewriter(adapter_dir)
    device = next(model.parameters()).device

    results = []
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i : i + batch_size]
        prompts = [f"neutralize: {s.strip()}" for s in batch]
        inputs = tokenizer(
            prompts,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                early_stopping=True,
            )

        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        results.extend([text.strip() for text in decoded])

    return results
