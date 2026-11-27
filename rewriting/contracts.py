"""Shared, dependency-free preprocessing used by Colab and application inference."""
from dataclasses import asdict, is_dataclass
import hashlib
import json
import re

PROMPT_VERSION = "newslens-v1"
SYNTHESIS_PREFIX = (
    "Write a factual news report using only the evidence below. Preserve names, "
    "numbers, dates, uncertainty and attribution. Attribute disagreements to "
    "their sources. Do not invent facts or present opinions as facts.\n\n"
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def normalize_articles(articles):
    result = []
    for index, article in enumerate(articles):
        article = asdict(article) if is_dataclass(article) else dict(article)
        text = article.get("clean_text") or article.get("raw_text") or ""
        if text.strip():
            result.append({"source": str(article.get("source") or f"source_{index + 1}"),
                           "text": " ".join(text.split())})
    return sorted(result, key=lambda item: (item["source"], item["text"]))


def synthesis_prompt(articles, tokenizer, max_input_tokens):
    """Round-robin complete sentences; exact token accounting, no tail truncation.

    A lead-sentence evidence baseline, not a factuality or salience detector.
    Duplicate text is removed within each source, preserving source provenance.
    """
    articles = normalize_articles(articles)
    if len(articles) < 2:
        raise ValueError("Synthesis requires at least two nonempty source articles")
    queues, selected = [], [[] for _ in articles]
    for article in articles:
        sentences = re.split(r"(?<=[.!?])\s+", article["text"])
        queues.append(list(dict.fromkeys(s.strip() for s in sentences if s.strip())))

    def render():
        return SYNTHESIS_PREFIX + "\n\n".join(
            f"=== {article['source']} ===\n" + "\n".join(
                f"[{i + 1}:{sid + 1}] {sentence}" for sid, sentence in rows
            ) for i, (article, rows) in enumerate(zip(articles, selected))
        )

    def length(text):
        return len(tokenizer.encode(text, add_special_tokens=True))

    # Budget each source equally first, so the first outlet cannot consume it all.
    empty_length = length(render())
    quota = (max_input_tokens - empty_length) // len(articles)
    if quota < 16:
        raise ValueError("Input budget cannot represent every source")
    for sid in range(max(map(len, queues))):
        for i, sentences in enumerate(queues):
            if sid >= len(sentences):
                continue
            candidate = (sid, sentences[sid])
            selected[i].append(candidate)
            source_text = "\n".join(f"[{i + 1}:{n + 1}] {s}" for n, s in selected[i])
            if length(source_text) > quota or length(render()) > max_input_tokens:
                selected[i].pop()
    if any(not rows for rows in selected):
        raise ValueError("A source has no complete sentence within its token budget; increase context length")
    prompt = render()
    coverage = [{"source": a["source"], "selected_sentences": len(rows),
                 "total_sentences": len(sentences),
                 "sentence_ids": [f"{i + 1}:{sid + 1}" for sid, _ in rows]}
                for i, (a, rows, sentences) in enumerate(zip(articles, selected, queues))]
    return prompt, {"input_tokens": length(prompt), "sources": coverage,
                    "partial_coverage": any(len(rows) < len(q) for rows, q in zip(selected, queues)),
                    "evidence": prompt}


def rewrite_prompt(text):
    return "neutralize: " + text.strip()


def preservation_flags(original, generated):
    """Cheap audit cues only; these are not semantic factuality scores."""
    # Evidence IDs such as [2:17] are provenance, not factual quantities.
    numbers = lambda text: set(re.findall(r"\b\d+(?:[.,]\d+)*%?", re.sub(r"\[\d+:\d+\]", "", text)))
    return {"missing_numbers": sorted(numbers(original) - numbers(generated)),
            "added_numbers": sorted(numbers(generated) - numbers(original)),
            "unchanged": original.strip() == generated.strip()}
