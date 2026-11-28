"""Local report generation. Legacy Gemini teacher caches are never served here."""
import json
import os
from pathlib import Path
import time
from dotenv import load_dotenv
from rewriting.contracts import digest, normalize_articles, synthesis_prompt
from rewriting.local_model import artifact_metadata, generate_text, load_local_model

load_dotenv()
CACHE_DIR = Path("data/local_report_cache")


def get_cached_report(event_id, cache_dir=Path("data/basil_neutral_reports")):
    """Legacy teacher data reader for dataset tools only, not application serving."""
    if Path(str(event_id)).name != str(event_id) or "/" in str(event_id) or "\\" in str(event_id):
        raise ValueError("Invalid event identifier")
    path = cache_dir / f"{event_id}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def synthesize_neutral_report(articles, event_id=None, model_dir=None, *, use_cache=True):
    model_dir = model_dir or os.getenv("SYNTHESIS_MODEL_DIR", "models/synthesizer")
    normalized = normalize_articles(articles)
    result = {"event_id": event_id, "report": "", "sources": [a["source"] for a in normalized],
              "word_count": 0, "method": "unavailable", "message": ""}
    if len(normalized) < 2:
        return dict(result, method="error", message="At least two source articles are required.")
    try:
        _, config, identity = artifact_metadata(model_dir, "synthesis")
        key = digest({"articles": normalized, "artifact": identity})
        cache_path = CACHE_DIR / f"{key}.json"
        if use_cache and cache_path.is_file():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cached = {}
            if cached.get("artifact_id") == identity and cached.get("report"):
                return dict(cached, event_id=event_id, method="cached_local_model")
        tokenizer, model, _, config, identity = load_local_model(model_dir, "synthesis")
        prompt, coverage = synthesis_prompt(articles, tokenizer, config["max_input_tokens"])
        start = time.perf_counter()
        report = generate_text(tokenizer, model, [prompt], config)[0]
        result.update(report=report, word_count=len(report.split()), method="local_model",
                      artifact_id=identity, experiment=config.get("experiment_id"),
                      trained=config.get("trained", False), prototype=config.get("prototype", False),
                      model_note=config.get("note"),
                      coverage=coverage, latency_seconds=round(time.perf_counter() - start, 3))
        if use_cache:
            import tempfile
            temporary = None
            try:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=CACHE_DIR,
                                                 suffix=".tmp", delete=False) as stream:
                    temporary = Path(stream.name)
                    json.dump(result, stream, ensure_ascii=False, indent=2)
                temporary.replace(cache_path)
            except OSError:
                result["cache_warning"] = "Report generated but could not be cached."
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        return result
    except FileNotFoundError:
        return dict(result, message="Train a synthesis configuration in Colab, extract its merged "
                    "artifact into models/synthesizer, then restart the backend.")
    except Exception as exc:
        return dict(result, method="error", message=f"Local generation failed: {type(exc).__name__}: {exc}")
