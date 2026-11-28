"""
Multi-source report written by a local LLM (Ollama), grounded in the
coverage digest's "everything reported" sentences.

The model never sees raw articles. It receives every point the outlets
reported, numbered [S1], [S2], ... with the outlets that carried each one,
grouped by theme in story order, and must cite those numbers after every
claim. The output is then checked automatically:

  * every citation must point to a real evidence sentence;
  * sentences without any citation are counted;
  * every number in the report must appear in the evidence;
  * outlets never cited are listed.

A report that fails a check is still returned, with the problems listed, so
the interface can warn instead of presenting it as clean. Reports are cached
by evidence content + model + prompt version.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

PROMPT_VERSION = "newslens-llm-report-v2"  # bump when prompt or output schema changes
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
LLM_REPORT_MODEL = os.getenv("LLM_REPORT_MODEL", "llama3.2:3b")
CACHE_DIR = Path("data/llm_report_cache")
# Keeps prompt + answer inside an 8k-token context on a 4 GB GPU
# (roughly 4 characters per token).
MAX_EVIDENCE_CHARS = 20_000
CONTEXT_TOKENS = 8192
MAX_OUTPUT_TOKENS = 900
WEAK_SUPPORT = 0.65

SYSTEM_PROMPT = """You are a careful news editor. You write one neutral news report from evidence sentences taken from several outlets.

Rules:
- Use ONLY facts stated in the evidence. Never add facts, numbers, names, dates or quotes that are not in the evidence.
- After EVERY sentence you write, cite the evidence it is based on, like [S3] or [S3][S12]. Use only numbers that exist in the evidence.
- When a claim comes from one outlet only, or outlets disagree, attribute it, e.g. "according to Fox".
- Use plain, neutral wording. Do not repeat loaded or emotional words from the evidence unless they are inside a quotation.
- Cover the main points of every theme. Prefer facts reported by more than one outlet.
- Write 4 to 7 short paragraphs. Start with one line "HEADLINE: <a neutral headline>". No other headings, lists or commentary."""

_CITE = re.compile(r"\[S(\d+)\]")
_NUMBER = re.compile(r"\b\d+(?:[.,]\d+)*%?")


def build_evidence(digest: dict) -> tuple[str, dict, bool]:
    """Numbered evidence text for the prompt, the id -> point map, and whether it was trimmed."""
    themes = [t for t in digest["themes"] if t["points"]]
    total = sum(len(p["sentence"]) for t in themes for p in t["points"])
    ratio = min(1.0, MAX_EVIDENCE_CHARS / total) if total else 1.0
    evidence, lines, n = {}, [], 0
    for theme in themes:
        keep = max(1, int(len(theme["points"]) * ratio)) if ratio < 1 else len(theme["points"])
        lines.append(f"\nTheme: {', '.join(theme['keywords'])}")
        for point in theme["points"][:keep]:
            n += 1
            evidence[n] = {"sentence": point["sentence"], "sources": point["reported_by"],
                           "flagged": point["flagged"]}
            lines.append(f"[S{n}] ({', '.join(point['reported_by'])}) {point['sentence']}")
    return "\n".join(lines).strip(), evidence, ratio < 1


def _numbers(text: str) -> set[str]:
    return {m.rstrip(".,").replace(",", "") for m in _NUMBER.findall(_CITE.sub(" ", text))}


def check_report(paragraphs: list[str], evidence: dict, sources: list[str]) -> dict:
    """Automatic grounding checks; `passed` only when nothing is wrong."""
    text = " ".join(paragraphs)
    cited = [int(i) for i in _CITE.findall(text)]
    invalid = sorted({i for i in cited if i not in evidence})
    evidence_numbers = set()
    for e in evidence.values():
        evidence_numbers |= _numbers(e["sentence"])
    unsupported = sorted(_numbers(text) - evidence_numbers)
    uncited = 0
    for para in paragraphs:
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z\"“])", para):
            if sentence.strip() and not _CITE.search(sentence):
                uncited += 1
    used = {s for i in cited if i in evidence for s in evidence[i]["sources"]}
    not_cited = [s for s in sources if s not in used]
    return {
        "citations": len(cited),
        "invalid_citations": invalid,
        "uncited_sentences": uncited,
        "unsupported_numbers": unsupported,
        "outlets_not_cited": not_cited,
        "passed": bool(cited) and not invalid and not unsupported and uncited == 0,
    }


def split_sentences(paragraphs: list[str], evidence: dict, embed=None) -> list[list[dict]]:
    """
    Per sentence: its text (citations removed), cited ids, and `support`, the
    best cosine similarity between the sentence and the evidence it cites.

    Citation checks only prove a cited sentence exists, not that it says what
    the report claims. Measured on the Mattis report (llama3.2:3b): faithful
    sentences scored 0.72-1.00 against their citations; claims that went
    beyond them ("widely criticized by lawmakers", "marks a significant
    shift") scored 0.37-0.64. Sentences below WEAK_SUPPORT are marked for the
    reader to check; this is a warning, not proof either way.
    """
    out = []
    for para in paragraphs:
        rows = []
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z\"“])", para):
            if not sentence.strip():
                continue
            ids = [i for i in dict.fromkeys(int(x) for x in _CITE.findall(sentence)) if i in evidence]
            text = re.sub(r"\s+([.,;:!?])", r"\1", _CITE.sub("", sentence)).strip()
            rows.append({"text": text, "cites": [str(i) for i in ids], "support": None})
        out.append(rows)
    if embed is not None:
        flat = [r for rows in out for r in rows if r["cites"]]
        if flat:
            claims = _unit(embed([r["text"] for r in flat]))
            ids = sorted({i for r in flat for i in r["cites"]}, key=int)
            vectors = dict(zip(ids, _unit(embed([evidence[int(i)]["sentence"] for i in ids]))))
            for r, claim in zip(flat, claims):
                r["support"] = round(max(float(claim @ vectors[i]) for i in r["cites"]), 3)
    for rows in out:
        for r in rows:
            r["weak"] = not r["cites"] or (r["support"] is not None and r["support"] < WEAK_SUPPORT)
    return out


def _unit(vectors):
    import numpy as np
    vectors = np.asarray(vectors, dtype=float)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


def parse_output(raw: str) -> tuple[str, list[str]]:
    """Split the model's answer into a headline and paragraphs."""
    lines = [l.strip() for l in raw.strip().splitlines()]
    headline = ""
    body = []
    for line in lines:
        if not headline and line.upper().startswith("HEADLINE:"):
            headline = line.split(":", 1)[1].strip().strip("*\"“” ")
        else:
            body.append(line)
    paragraphs, current = [], []
    for line in body:
        if line:
            current.append(line.lstrip("#* ").strip())
        elif current:
            paragraphs.append(" ".join(current))
            current = []
    if current:
        paragraphs.append(" ".join(current))
    return headline, [p for p in paragraphs if p]


def _ollama_chat(system: str, user: str, model: str) -> str:
    import requests

    response = requests.post(f"{OLLAMA_URL}/api/chat", timeout=600, json={
        "model": model, "stream": False,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "options": {"temperature": 0.2, "seed": 42, "num_ctx": CONTEXT_TOKENS,
                    "num_predict": MAX_OUTPUT_TOKENS},
    })
    response.raise_for_status()
    return response.json()["message"]["content"]


def write_report(digest: dict, *, model: str = LLM_REPORT_MODEL, chat=_ollama_chat,
                 embed=None, use_cache: bool = True, cache_dir: Path = CACHE_DIR) -> dict:
    evidence_text, evidence, trimmed = build_evidence(digest)
    sources = digest["sources"]
    base = {"method": "unavailable", "model": model, "sources": sources}
    if len(evidence) < 2:
        return dict(base, method="error", message="Not enough evidence sentences to write a report.")

    key = hashlib.sha256(json.dumps(
        {"evidence": evidence_text, "model": model, "prompt": PROMPT_VERSION, "system": SYSTEM_PROMPT},
        sort_keys=True).encode()).hexdigest()
    cache_path = cache_dir / f"{key}.json"
    if use_cache and cache_path.is_file():
        try:
            return dict(json.loads(cache_path.read_text(encoding="utf-8")), method="cached_local_llm")
        except (OSError, ValueError):
            pass

    user = ("Evidence sentences, grouped by theme in story order. Each line: [id] (outlets) sentence.\n\n"
            f"{evidence_text}\n\nWrite the report now, citing [S#] after every sentence.")
    started = time.perf_counter()
    try:
        raw = chat(SYSTEM_PROMPT, user, model)
    except Exception as exc:
        return dict(base, message=(
            f"The local model is not reachable ({type(exc).__name__}). Start Ollama and make sure "
            f"'{model}' is downloaded (ollama pull {model})."))
    headline, paragraphs = parse_output(raw)
    if not paragraphs:
        return dict(base, method="error", message="The local model returned an empty report.")

    sentences = split_sentences(paragraphs, evidence, embed)
    checks = check_report(paragraphs, evidence, sources)
    checks["weakly_supported"] = sum(r["weak"] and bool(r["cites"]) for rows in sentences for r in rows)
    result = dict(base, method="local_llm", headline=headline, paragraphs=paragraphs,
                  sentences=sentences, evidence={str(k): v for k, v in evidence.items()},
                  evidence_trimmed=trimmed, checks=checks,
                  latency_seconds=round(time.perf_counter() - started, 1), prompt_version=PROMPT_VERSION)
    if use_cache:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        except OSError:
            result["cache_warning"] = "Report generated but could not be cached."
    return result
