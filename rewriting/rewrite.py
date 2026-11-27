"""Sentence rewriting with the exported Colab model and shared prompt contract."""
from rewriting.contracts import rewrite_prompt
from rewriting.local_model import generate_text, load_local_model


def load_rewriter(adapter_dir):
    tokenizer, model, _, _, _ = load_local_model(adapter_dir, "rewriting")
    return tokenizer, model


def rewrite_sentence(sentence, adapter_dir):
    return rewrite_batch([sentence], adapter_dir, batch_size=1)[0]


def rewrite_batch(sentences, adapter_dir, batch_size=8, num_beams=None, max_new_tokens=None):
    if not sentences:
        return []
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    tokenizer, model, _, config, _ = load_local_model(adapter_dir, "rewriting")
    config = dict(config)
    if num_beams is not None:
        config["num_beams"] = num_beams
    if max_new_tokens is not None:
        config["max_new_tokens"] = max_new_tokens
    results = []
    for start in range(0, len(sentences), batch_size):
        batch = sentences[start:start + batch_size]
        prompts = [rewrite_prompt(s) for s in batch]
        safe = [i for i, p in enumerate(prompts)
                if len(tokenizer.encode(p, add_special_tokens=True)) <= config["max_input_tokens"]]
        rewritten = list(batch)
        if safe:
            generated = generate_text(tokenizer, model, [prompts[i] for i in safe], config)
            for i, text in zip(safe, generated):
                rewritten[i] = text
        results.extend(rewritten)
    return results
