"""
Multi-Document Bias-Neutral Synthesis Inference Engine.

Synthesizes multiple news articles into a unified, bias-neutral news report.
Supports:
1. Precomputed report lookup (for BASIL events)
2. Fine-tuned model generation (if models/synthesizer is present)
3. Zero-shot Gemini synthesis (for live GDELT events)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

_loaded_model = None
_loaded_tokenizer = None


def load_synthesis_model(model_dir: str = "models/synthesizer"):
    """Loads fine-tuned multi-document synthesis model from disk."""
    global _loaded_model, _loaded_tokenizer
    if _loaded_model is not None:
        return _loaded_tokenizer, _loaded_model

    path = Path(model_dir)
    if not path.exists():
        return None, None

    try:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        import torch

        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_dir)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()

        _loaded_tokenizer = tokenizer
        _loaded_model = model
        return tokenizer, model
    except Exception as e:
        print(f"Notice: Could not load local synthesis model from {model_dir}: {e}")
        return None, None


def get_cached_report(event_id: str, cache_dir: Path = Path("data/basil_neutral_reports")) -> dict | None:
    """Checks for a precomputed report in data/basil_neutral_reports/."""
    json_path = cache_dir / f"{event_id}.json"
    if json_path.exists():
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass

    txt_path = cache_dir / f"{event_id}.txt"
    if txt_path.exists():
        try:
            with open(txt_path, "r", encoding="utf-8") as f:
                return {
                    "event_id": event_id,
                    "report": f.read().strip(),
                    "sources": [],
                    "word_count": len(txt_path.read_text(encoding="utf-8").split()),
                }
        except Exception:
            pass

    return None


def _write_cached_report(event_id: str, report_data: dict, cache_dir: Path = Path("data/basil_neutral_reports")) -> None:
    """Persists a generated report so a repeat view of the same event doesn't re-call the API."""
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        with open(cache_dir / f"{event_id}.json", "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"Notice: could not cache neutral report for event {event_id}: {e}")


def synthesize_neutral_report(
    articles: list[dict],
    event_id: str | None = None,
    model_dir: str = "models/synthesizer",
) -> dict:
    """
    Synthesizes multiple source articles into a single bias-neutral news report.
    Returns:
      {
        "event_id": str | None,
        "report": str,
        "sources": list[str],
        "word_count": int,
        "method": "cached" | "local_model" | "gemini_zeroshot"
      }
    """
    # 1. Check precomputed cache
    if event_id:
        cached = get_cached_report(str(event_id))
        if cached and cached.get("report"):
            return {
                "event_id": event_id,
                "report": cached["report"],
                "sources": cached.get("sources", [a.get("source", "") for a in articles]),
                "word_count": cached.get("word_count", len(cached["report"].split())),
                "method": "cached",
            }

    if not articles:
        return {
            "event_id": event_id,
            "report": "No articles provided to synthesize.",
            "sources": [],
            "word_count": 0,
            "method": "none",
        }

    sources = [a.get("source", f"Source {i+1}") for i, a in enumerate(articles)]

    # 2. Check local fine-tuned model
    tokenizer, model = load_synthesis_model(model_dir)
    if tokenizer and model:
        import torch

        prompt = "Synthesize these news reports into a bias-neutral article:\n\n"
        for a in articles:
            prompt += f"=== {a.get('source', '').upper()} ===\n{a.get('clean_text') or a.get('raw_text', '')}\n"

        device = next(model.parameters()).device
        inputs = tokenizer(prompt, return_tensors="pt", max_length=2048, truncation=True).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=512,
                num_beams=4,
                length_penalty=1.0,
                early_stopping=True,
            )
        report = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        return {
            "event_id": event_id,
            "report": report,
            "sources": sources,
            "word_count": len(report.split()),
            "method": "local_model",
        }

    # 3. Fallback to Gemini zero-shot synthesis
    if os.getenv("GEMINI_API_KEY"):
        from ingestion.gemini_neutralize import synthesize_event_report
        try:
            report = synthesize_event_report(articles)
            if not report or not report.strip():
                raise RuntimeError("Gemini returned an empty report")
            result = {
                "event_id": event_id,
                "report": report,
                "sources": sources,
                "word_count": len(report.split()),
                "method": "gemini_zeroshot",
            }
            # Cache so re-viewing this event doesn't spend API quota again. Only
            # meaningful for BASIL events (event_id is None for live events here).
            if event_id:
                _write_cached_report(str(event_id), result)
            return result
        except Exception as e:
            err_text = str(e)
            if "429" in err_text or "RESOURCE_EXHAUSTED" in err_text or "quota" in err_text.lower():
                friendly = "Gemini API daily quota is currently exhausted. Please try again later (quotas reset daily)."
            else:
                friendly = f"Neutral report synthesis failed: {err_text[:300]}"
            return {
                "event_id": event_id,
                "report": friendly,
                "sources": sources,
                "word_count": 0,
                "method": "error",
            }

    return {
        "event_id": event_id,
        "report": (
            "Neutral report synthesis requires either precomputed BASIL reports, "
            "a fine-tuned model in models/synthesizer, or GEMINI_API_KEY set in .env."
        ),
        "sources": sources,
        "word_count": 0,
        "method": "unavailable",
    }
