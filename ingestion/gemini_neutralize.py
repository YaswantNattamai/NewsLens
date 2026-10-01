"""
Gemini Targeted Multi-Perspective Sentence Neutralization Module.

Replaces the earlier full-article rewrite design with targeted,
sentence-level multi-perspective synthesis:
1. Identifies biased sentences from BASIL's gold annotations (via `label_article`).
2. Finds the single nearest-neighbor corroborating sentence from each of the
   other two outlets covering the same event using `all-MiniLM-L6-v2`.
3. Prompts Gemini 3.6 Flash with the biased sentence + cross-outlet context
   to produce an objective, fact-preserving, multi-source neutral sentence.
4. Caches each response to disk immediately.
5. Saves neutralized articles under `data/basil_synthetic/<event_id>/neutral.json`
   and appends pairs to `data/basil_synthetic/pairs.jsonl`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from dotenv import load_dotenv
import numpy as np
import requests
from sentence_transformers import util

from ingestion.basil_loader import list_event_ids, load_event, BASIL_DATA_DIR
from preprocessing.clean import to_sentences
from analysis.bias_classifier import label_article
from analysis.framing import get_model

load_dotenv()

# gemini-3.6-flash is the reliable model on this key's plan; it occasionally
# returns 503 (transient overload), which is worth retrying. gemini-3.8-flash
# and its gemini-flash-latest alias share a separate, much smaller free-tier
# quota (observed limit: 20 requests/day) that exhausts almost immediately
# under any real workload, at which point they return 429 RESOURCE_EXHAUSTED
# forever until the quota resets — retrying them is pointless, so they're
# tried at most once each, only after the primary model is truly unusable.
PRIMARY_MODEL = "gemini-3.6-flash"
FALLBACK_MODELS = ["gemini-flash-latest", "gemini-3.8-flash"]
DEFAULT_MODEL = PRIMARY_MODEL
PRIMARY_MAX_RETRIES = 4
PRIMARY_BACKOFF_BASE_SEC = 2

SYSTEM_PROMPT = (
    "You are an expert impartial news editor adhering to strict Neutral Point of View (NPOV) principles. "
    "Below is a sentence from a news article flagged as containing partisan bias, loaded language, "
    "or editorial spin, along with how other news outlets reported the same fact or sub-event.\n\n"
    "TASK:\n"
    "Write a single, concise, strictly bias-neutral sentence that captures the factual core "
    "of the statement without sensationalism, emotional wording, or partisan framing. "
    "Preserve all facts, numbers, and attributions accurately.\n"
    "Output ONLY the rewritten neutral sentence. Do not include quotes, preamble, or explanations."
)


def _get_cache_path(cache_dir: Path, event_id: str, source: str, sentence: str) -> Path:
    key_str = f"{event_id}:{source}:{sentence.strip()}"
    digest = hashlib.sha256(key_str.encode("utf-8")).hexdigest()
    return cache_dir / f"{digest}.json"


def _call_gemini_model(model: str, key: str, prompt: str) -> tuple[int, str, str | None]:
    """
    Makes one HTTP call to `model`. Returns (status_code, text_or_error, neutral_text).
    neutral_text is only set on a 200 with a usable candidate.
    status_code is -1 for a timeout/connection error (text_or_error holds the message).
    """
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2},
    }
    try:
        resp = requests.post(url, json=payload, timeout=30)
    except requests.Timeout as e:
        return -1, f"Timeout on {model}: {e}", None
    except requests.RequestException as e:
        return -1, f"RequestException on {model}: {e}", None

    if resp.status_code == 200:
        data = resp.json()
        candidates = data.get("candidates", [])
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            if parts:
                neutral_text = parts[0].get("text", "").strip()
                if neutral_text.startswith('"') and neutral_text.endswith('"') and len(neutral_text) > 2:
                    neutral_text = neutral_text[1:-1].strip()
                if neutral_text:
                    return 200, "", neutral_text
        return 200, f"Empty candidate from {model}", None

    return resp.status_code, f"HTTP {resp.status_code} on {model}: {resp.text[:200]}", None


def _generate_with_retries(key: str, prompt: str) -> tuple[str | None, str | None]:
    """
    Shared retry/fallback orchestration used by every Gemini call in this module.

    - PRIMARY_MODEL is retried up to PRIMARY_MAX_RETRIES times with exponential backoff,
      since its failures (503 high-demand, timeouts) are typically transient.
    - If PRIMARY_MODEL returns 429 (quota exhausted), further retries on it are pointless,
      so we move directly to FALLBACK_MODELS, trying each once (with one short retry on a
      transient error, immediate skip on 429, since they share a separate, easily-exhausted quota).

    Returns (text, error): on success, (text, None); on total failure, (None, last_error_message).
    """
    last_err = None

    for attempt in range(PRIMARY_MAX_RETRIES):
        status, err, text = _call_gemini_model(PRIMARY_MODEL, key, prompt)
        if status == 200 and text:
            return text, None
        last_err = err
        if status == 429:
            print(f"\n[429 quota exhausted on {PRIMARY_MODEL}] Moving to fallback models...", flush=True)
            break
        wait_sec = PRIMARY_BACKOFF_BASE_SEC * (2 ** attempt)
        print(f"\n[{status} on {PRIMARY_MODEL}] Backing off for {wait_sec}s "
              f"(attempt {attempt + 1}/{PRIMARY_MAX_RETRIES})...", flush=True)
        time.sleep(wait_sec)

    for model in FALLBACK_MODELS:
        status, err, text = _call_gemini_model(model, key, prompt)
        if status == 200 and text:
            return text, None
        last_err = err
        if status == 429:
            print(f"\n[429 quota exhausted on {model}] Skipping.", flush=True)
            continue
        print(f"\n[{status} on {model}] Retrying once in 2s...", flush=True)
        time.sleep(2)
        status, err, text = _call_gemini_model(model, key, prompt)
        if status == 200 and text:
            return text, None
        last_err = err

    return None, last_err


SYNTHESIS_SYSTEM_PROMPT = (
    "You are an expert impartial news editor adhering to strict Neutral Point of View (NPOV) principles. "
    "Below are several news articles from different outlets covering the SAME event. They may disagree on "
    "emphasis, framing, or word choice, and each may omit facts the others include.\n\n"
    "TASK:\n"
    "Write a single, unified, bias-neutral news report that synthesizes what all the outlets agree happened. "
    "Preserve every distinct fact, number, date, and attribution from every source — do not drop information "
    "just because only one outlet reported it. Do not editorialize, speculate, or take a side. Write in plain, "
    "objective news prose (a few paragraphs), not a bulleted list.\n"
    "Output ONLY the synthesized report text. Do not include a title, preamble, or explanation of what you did."
)


def synthesize_event_report(
    articles: list[dict],
    api_key: str | None = None,
    max_chars_per_article: int = 6000,
) -> str:
    """
    Zero-shot multi-document synthesis: combines several outlets' coverage of one
    event into a single bias-neutral report via one Gemini call. Used by
    rewriting/synthesize.py as the live-event fallback when no precomputed BASIL
    report or fine-tuned synthesizer model is available.

    `articles` is a list of dicts with at least "source" and "clean_text" (or
    "raw_text") keys — matches the row shape the /neutral-report endpoint reads
    straight from the `articles` table.

    Raises RuntimeError on total API failure — callers are expected to catch this
    and surface a friendly message (rewriting/synthesize.py already does).
    """
    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("GEMINI_API_KEY is not set. Please add GEMINI_API_KEY to your .env file.")

    article_blocks = []
    for a in articles:
        source = (a.get("source") or "unknown").upper()
        text = (a.get("clean_text") or a.get("raw_text") or "").strip()
        if not text:
            continue
        article_blocks.append(f"=== {source} ===\n{text[:max_chars_per_article]}")

    if not article_blocks:
        raise ValueError("No article text provided to synthesize.")

    prompt = (
        f"{SYNTHESIS_SYSTEM_PROMPT}\n\n"
        + "\n\n".join(article_blocks)
        + "\n\nSYNTHESIZED NEUTRAL REPORT:"
    )

    report, err = _generate_with_retries(key, prompt)
    if report:
        return report

    raise RuntimeError(f"Gemini synthesis failed on all models: {err}")


def query_gemini_neutral_sentence(
    target_sentence: str,
    target_source: str,
    cross_outlet_context: list[tuple[str, str]],
    api_key: str | None = None,
    cache_dir: Path | None = None,
    event_id: str = "",
) -> tuple[str, bool]:
    """
    Synthesizes a single neutral sentence from a biased sentence and cross-outlet context.
    Checks disk cache first (a cache hit is always a prior success — failures are never
    cached, so they get a fresh attempt on the next run).

    Retry strategy:
    - PRIMARY_MODEL is retried up to PRIMARY_MAX_RETRIES times with exponential backoff,
      since its failures (503 high-demand, timeouts) are typically transient.
    - If PRIMARY_MODEL returns 429 (quota exhausted), further retries on it are pointless,
      so we move directly to FALLBACK_MODELS, trying each once.
    - FALLBACK_MODELS are tried once each (a short single retry on a transient error, an
      immediate skip on 429) since they're known to share a separate, easily-exhausted quota.

    Returns (text, success). On total failure, text is the original `target_sentence`
    and success is False — callers MUST check this flag rather than assume the returned
    text is an actual neutral rewrite.
    """
    if cache_dir is not None and event_id:
        cache_file = _get_cache_path(cache_dir, event_id, target_source, target_sentence)
        if cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    cached_data = json.load(f)
                    cached_text = cached_data.get("neutral_sentence", "").strip()
                    if cached_text:
                        return cached_text, True
            except Exception:
                pass

    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("GEMINI_API_KEY is not set. Please add GEMINI_API_KEY to your .env file.")

    context_lines = []
    for src, text in cross_outlet_context:
        context_lines.append(f"- {src.upper()}: \"{text.strip()}\"")
    context_block = "\n".join(context_lines) if context_lines else "None available."

    prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"TARGET BIASED SENTENCE ({target_source.upper()}):\n"
        f"\"{target_sentence.strip()}\"\n\n"
        f"CROSS-OUTLET PERSPECTIVES:\n"
        f"{context_block}\n\n"
        f"NEUTRAL REWRITE:"
    )

    def _write_cache(neutral_text: str) -> None:
        if cache_dir is not None and event_id:
            cache_file = _get_cache_path(cache_dir, event_id, target_source, target_sentence)
            cache_dir.mkdir(parents=True, exist_ok=True)
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "event_id": event_id,
                        "source": target_source,
                        "target_sentence": target_sentence,
                        "cross_outlet_context": cross_outlet_context,
                        "neutral_sentence": neutral_text,
                    },
                    f,
                    indent=2,
                )

    neutral_text, err = _generate_with_retries(key, prompt)
    if neutral_text:
        _write_cache(neutral_text)
        return neutral_text, True

    print(f"\n[Warning] Failed Gemini rewrite on all models: {err}. Keeping original sentence "
          f"(pair will be marked success=False).")
    return target_sentence, False


def neutralize_event(
    event_id: str,
    basil_dir: Path = BASIL_DATA_DIR,
    output_dir: Path = Path("data/basil_synthetic"),
    api_key: str | None = None,
    delay_sec: float = 0.5,
) -> list[dict]:
    """
    Performs targeted multi-perspective sentence neutralization for one BASIL event.
    1. Loads articles for event_id.
    2. Identifies biased sentences from BASIL gold bias spans via label_article().
    3. Finds single-nearest-neighbor sentence from other outlets using get_model().
    4. Calls Gemini to rewrite biased sentence into neutral consensus sentence.
    5. Saves data/basil_synthetic/<event_id>/neutral.json and appends to pairs.jsonl.
    """
    articles = load_event(event_id, basil_dir=basil_dir, include_neutral=False)
    if not articles:
        return []

    cache_dir = output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    event_output_dir = output_dir / event_id
    event_output_dir.mkdir(parents=True, exist_ok=True)
    pairs_file = output_dir / "pairs.jsonl"

    # Reuse singleton sentence transformer
    embedder = get_model()

    # Pre-extract sentences, labels, and embeddings for all articles in this event
    art_data = {}
    for art in articles:
        labeled = label_article(art)
        sents = [r.sentence for r in labeled]
        embeddings = embedder.encode(sents) if sents else np.empty((0, 384))
        art_data[art.source] = {
            "article": art,
            "labeled": labeled,
            "sentences": sents,
            "embeddings": embeddings,
        }

    new_pairs: list[dict] = []
    neutralized_articles: list[dict] = []
    n_success = 0
    n_failed = 0

    # Read existing pairs to avoid duplicate appends to pairs.jsonl. Only pairs that
    # previously SUCCEEDED count as "already done" — a pair that failed (fell back to
    # the original sentence) is deliberately left eligible for retry on a later run,
    # e.g. after a daily quota resets. `success` defaults to True for older pairs.jsonl
    # rows written before this field existed, matching their original behavior.
    existing_pair_keys = set()
    if pairs_file.exists():
        with open(pairs_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        p_obj = json.loads(line)
                        if p_obj.get("success", True):
                            existing_pair_keys.add(
                                (p_obj.get("event_id"), p_obj.get("source"), p_obj.get("biased_sentence"))
                            )
                    except json.JSONDecodeError:
                        continue

    for source, data in art_data.items():
        original_article = data["article"]
        labeled_sents = data["labeled"]
        neutralized_sents = []

        other_sources = [s for s in art_data.keys() if s != source]

        for r in labeled_sents:
            sent = r.sentence
            if r.label == 1:
                # Biased sentence — retrieve nearest neighbor from each other source
                cross_context: list[tuple[str, str]] = []
                emb_sent = embedder.encode(sent)

                for other_src in other_sources:
                    other_embs = art_data[other_src]["embeddings"]
                    other_sents = art_data[other_src]["sentences"]
                    if len(other_sents) > 0 and other_embs.shape[0] > 0:
                        sims = util.cos_sim(emb_sent, other_embs)[0].numpy()
                        best_idx = int(np.argmax(sims))
                        cross_context.append((other_src, other_sents[best_idx]))

                # Prompt Gemini for objective neutral sentence
                neutral_sent, success = query_gemini_neutral_sentence(
                    target_sentence=sent,
                    target_source=source,
                    cross_outlet_context=cross_context,
                    api_key=api_key,
                    cache_dir=cache_dir,
                    event_id=event_id,
                )
                if success:
                    n_success += 1
                else:
                    n_failed += 1

                pair_record = {
                    "event_id": event_id,
                    "source": source,
                    "biased_sentence": sent,
                    "cross_outlet_context": [c[1] for c in cross_context],
                    "neutral_sentence": neutral_sent,
                    "success": success,
                }
                new_pairs.append(pair_record)

                # Append to pairs.jsonl immediately if not already present
                pair_key = (event_id, source, sent)
                if pair_key not in existing_pair_keys:
                    with open(pairs_file, "a", encoding="utf-8") as pf:
                        pf.write(json.dumps(pair_record, ensure_ascii=False) + "\n")
                    existing_pair_keys.add(pair_key)

                neutralized_sents.append(neutral_sent)
                if delay_sec > 0:
                    time.sleep(delay_sec)
            else:
                # Neutral sentence — preserved as-is
                neutralized_sents.append(sent)

        neutralized_articles.append({
            "event_id": event_id,
            "source": source,
            "raw_text": " ".join(neutralized_sents),
            "url": original_article.url,
            "bias_spans": [],
        })

    # Save data/basil_synthetic/<event_id>/neutral.json
    neutral_json_path = event_output_dir / "neutral.json"
    with open(neutral_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "event_id": event_id,
                "sources": list(art_data.keys()),
                "articles": neutralized_articles,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    if n_failed:
        print(f"  [{event_id}] {n_success} succeeded, {n_failed} FAILED "
              f"(fell back to the original sentence — see \"success\": false rows in pairs.jsonl).")

    return new_pairs


def run_pipeline(
    basil_dir: Path = BASIL_DATA_DIR,
    output_dir: Path = Path("data/basil_synthetic"),
    limit_events: int | None = None,
    delay_sec: float = 0.5,
    api_key: str | None = None,
):
    event_ids = list_event_ids(basil_dir)
    if limit_events:
        event_ids = event_ids[:limit_events]

    output_dir.mkdir(parents=True, exist_ok=True)
    total_events = len(event_ids)

    print("=" * 75)
    print("NEWSLENS — TARGETED MULTI-PERSPECTIVE SENTENCE NEUTRALIZATION")
    print(f"Total events to process : {total_events}")
    print(f"Source BASIL dir (raw)  : {basil_dir.resolve()} (READ ONLY)")
    print(f"Target Output dir       : {output_dir.resolve()}")
    print("=" * 75)

    total_pairs = 0
    total_success = 0
    total_failed = 0
    for idx, eid in enumerate(event_ids, 1):
        print(f"\n[{idx}/{total_events}] Processing Event: {eid} ...", flush=True)
        pairs = neutralize_event(
            event_id=eid,
            basil_dir=basil_dir,
            output_dir=output_dir,
            api_key=api_key,
            delay_sec=delay_sec,
        )
        total_pairs += len(pairs)
        event_success = sum(1 for p in pairs if p.get("success"))
        event_failed = len(pairs) - event_success
        total_success += event_success
        total_failed += event_failed
        print(f"  Done -> {len(pairs)} biased sentences processed "
              f"({event_success} neutralized, {event_failed} failed).")

    print("\n" + "=" * 75)
    print(f"PIPELINE COMPLETE: {total_pairs} pairs processed across {total_events} events.")
    print(f"  Succeeded (real Gemini rewrite): {total_success}")
    print(f"  Failed (fell back to original) : {total_failed}")
    if total_failed:
        print(f"  NOTE: filter pairs.jsonl on \"success\": true before using it as training/eval data.")
    print(f"Pairs saved to : {output_dir / 'pairs.jsonl'}")
    print("=" * 75)


def main():
    parser = argparse.ArgumentParser(
        description="Run targeted multi-perspective sentence neutralization on BASIL."
    )
    parser.add_argument(
        "--basil-dir",
        type=Path,
        default=BASIL_DATA_DIR,
        help="Path to raw BASIL data directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/basil_synthetic"),
        help="Directory to save synthetic pairs and neutralized articles",
    )
    parser.add_argument(
        "--limit-events",
        type=int,
        default=None,
        help="Optional limit on number of events to process (e.g. --limit-events 1 for dry runs)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Delay in seconds between API requests",
    )
    args = parser.parse_args()

    run_pipeline(
        basil_dir=args.basil_dir,
        output_dir=args.output_dir,
        limit_events=args.limit_events,
        delay_sec=args.delay,
    )


if __name__ == "__main__":
    main()
