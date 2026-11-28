"""
Coverage digest: an extractive, theme-by-theme view of how each outlet
covered one event, built from the outlets' own sentences.

Nothing here is generated text. For every theme (an event-local cluster of
sentences) the digest shows:
  * coverage   - how much of each outlet's article falls in the theme,
                 as a share of that article (so long articles don't dominate);
  * entries    - one real sentence per outlet, preferring sentences the bias
                 classifier did NOT flag; flagged ones carry a badge, and any
                 rewrite is shown as word-level edits over the original;
  * not_covered- outlets with no sentence in the theme;
  * details    - specific sentences with no close counterpart in at least
                 one other outlet ("reported by A, B; missing from C").

The number of themes is chosen per event (silhouette score over 3..8)
instead of the fixed four used by the narrative-clusters panel and the
eight-feature classifier, which both stay unchanged.

`build_digest` is pure (embedding and keyword functions are injected) so it
can be tested without models; `build_event_digest` wires it to the database.
"""
from __future__ import annotations

import difflib
from statistics import median

import numpy as np

MIN_THEMES, MAX_THEMES = 3, 8
# Two sentences from different outlets "report the same detail" above this
# cosine similarity (MiniLM). Stricter than the 0.5 framing floor, which only
# asks whether passages are comparable at all.
DETAIL_MATCH = 0.6
# Above this, two outlets' chosen sentences are shown once, as shared.
AGREEMENT = 0.8
MAX_DETAILS_PER_THEME = 3
# Sentences from different outlets are shown once, as one point, only when
# they are near-identical (e.g. syndicated wire copy). Sentence embeddings
# measure topic similarity, not "same fact": on BASIL event 01c59743 a 0.6
# threshold merged "Mr. Mattis refused." with "Mattis has denied having said
# that.", and even 0.75 merged two different facts. So the points list makes
# no claim about which outlets omitted a point.
POINT_MATCH = 0.85
# An outlet that devotes under this share of its article to a theme is
# reported as "barely covered" (it has a sentence or two, but little more).
BARELY_COVERED = 0.10
MIN_DETAIL_WORDS = 8


def _normalize(vectors) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


def choose_themes(embeddings: np.ndarray, seed: int = 42) -> np.ndarray:
    """KMeans labels with k picked by silhouette score in [3, 8] (ties -> fewer themes)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    n = len(embeddings)
    if n <= MIN_THEMES:
        return np.zeros(n, dtype=int)
    best = None
    for k in range(MIN_THEMES, min(MAX_THEMES, n - 1) + 1):
        labels = KMeans(n_clusters=k, random_state=seed, n_init="auto").fit(embeddings).labels_
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(embeddings, labels)
        if best is None or score > best[0] + 1e-9:
            best = (score, labels)
    return best[1] if best else np.zeros(n, dtype=int)


def group_points(embeddings: np.ndarray) -> np.ndarray:
    """
    Group sentences that say the same thing (average cosine >= POINT_MATCH),
    across all outlets. Every sentence gets exactly one point label, so no
    sentence is ever dropped from the "everything reported" list.
    """
    from sklearn.cluster import AgglomerativeClustering

    n = len(embeddings)
    if n < 2:
        return np.zeros(n, dtype=int)
    return AgglomerativeClustering(
        n_clusters=None, metric="cosine", linkage="average",
        distance_threshold=1 - POINT_MATCH,
    ).fit(embeddings).labels_


def _point(members, rows, vectors, sources, flagged):
    """One reported point: a representative sentence plus each outlet's wording."""
    centroid = _normalize(vectors[members].mean(axis=0, keepdims=True))[0]
    ranked = sorted(members, key=lambda i: -float(vectors[i] @ centroid))
    clean = [i for i in ranked if (rows[i][0], rows[i][1]) not in flagged]
    rep = (clean or ranked)[0]
    reported_by = [s for s in sources if any(rows[i][0] == s for i in members)]
    variants = []
    for s in reported_by:
        if s == rows[rep][0]:
            continue
        own = [i for i in ranked if rows[i][0] == s]
        best = next((i for i in own if (s, rows[i][1]) not in flagged), own[0])
        variants.append({"source": s, "sentence": rows[best][1],
                         "flagged": (s, rows[best][1]) in flagged})
    return {
        "sentence": rows[rep][1],
        "source": rows[rep][0],
        "flagged": (rows[rep][0], rows[rep][1]) in flagged,
        "reported_by": reported_by,
        "variants": variants,
        "sentences": len(members),
        "story_position": median(rows[i][2] for i in members),
    }


def edit_segments(original: str, rewritten: str) -> list[dict] | None:
    """Word-level diff of a rewrite against its original; None if unchanged."""
    a, b = original.split(), rewritten.split()
    if a == b:
        return None
    segments = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes():
        if op == "equal":
            segments.append({"op": "same", "text": " ".join(a[i1:i2])})
            continue
        if i2 > i1:
            segments.append({"op": "removed", "text": " ".join(a[i1:i2])})
        if j2 > j1:
            segments.append({"op": "added", "text": " ".join(b[j1:j2])})
    return segments


def build_digest(articles, embed, keywords, flagged=frozenset(), rewrites=None, seed: int = 42) -> dict:
    """
    articles: [{"source": str, "sentences": [str, ...]}, ...] in a fixed order.
    embed:    list[str] -> array (n, d).   keywords: str -> list[str].
    flagged:  {(source, sentence)} predicted biased.
    rewrites: {(source, sentence): rewritten_sentence}.
    """
    rewrites = rewrites or {}
    sources = [a["source"] for a in articles]
    rows = []  # (source, sentence, position in article 0..1)
    for article in articles:
        sentences = [s for s in article["sentences"] if s.strip()]
        for i, sentence in enumerate(sentences):
            rows.append((article["source"], sentence, i / max(len(sentences) - 1, 1)))
    result = {"method": "extractive_digest", "sources": sources, "themes": [],
              "not_covered_by_source": {s: [] for s in sources}}
    if len(sources) < 2 or not rows:
        return result

    vectors = _normalize(embed([r[1] for r in rows]))
    labels = choose_themes(vectors, seed=seed)
    by_source = {s: [i for i, r in enumerate(rows) if r[0] == s] for s in sources}
    totals = {s: len(ix) for s, ix in by_source.items()}

    # Every sentence belongs to exactly one point; each point is filed under
    # the theme most of its sentences fall in.
    point_labels = group_points(vectors)
    points_by_theme: dict[int, list[dict]] = {}
    for p in sorted(set(point_labels)):
        members = [i for i in range(len(rows)) if point_labels[i] == p]
        theme_votes = np.bincount([labels[i] for i in members])
        points_by_theme.setdefault(int(np.argmax(theme_votes)), []).append(
            _point(members, rows, vectors, sources, flagged))

    themes = []
    for label in sorted(set(labels)):
        members = [i for i in range(len(rows)) if labels[i] == label]
        centroid = _normalize(vectors[members].mean(axis=0, keepdims=True))[0]
        centrality = {i: float(vectors[i] @ centroid) for i in members}
        ranked = sorted(members, key=lambda i: -centrality[i])

        coverage = {}
        for s in sources:
            count = sum(1 for i in members if rows[i][0] == s)
            coverage[s] = {"sentences": count,
                           "share_of_article": count / totals[s] if totals[s] else 0.0}
        not_covered = [s for s in sources if coverage[s]["sentences"] == 0]
        barely_covered = [s for s in sources if coverage[s]["sentences"] > 0
                          and coverage[s]["share_of_article"] < BARELY_COVERED]

        # One sentence per outlet: most central unflagged, else most central flagged.
        chosen = []
        for s in sources:
            own = [i for i in ranked if rows[i][0] == s]
            if not own:
                continue
            clean = [i for i in own if (s, rows[i][1]) not in flagged]
            chosen.append(clean[0] if clean else own[0])
        entries, used = [], set()
        for i in chosen:
            if i in used:
                continue
            group = [i] + [j for j in chosen
                           if j != i and j not in used and float(vectors[i] @ vectors[j]) >= AGREEMENT]
            used.update(group)
            source, sentence, _ = rows[i]
            is_flagged = (source, sentence) in flagged
            rewrite = rewrites.get((source, sentence))
            entries.append({
                "sources": [rows[j][0] for j in group],
                "sentence": sentence,
                "flagged": is_flagged,
                "edits": edit_segments(sentence, rewrite) if (is_flagged and rewrite) else None,
            })

        # Details some outlets reported and others did not.
        candidates = []
        shown = set(chosen)
        for i in ranked:
            source, sentence, _ = rows[i]
            if i in shown or len(sentence.split()) < MIN_DETAIL_WORDS:
                continue
            covered_by = [source] + [
                s for s in sources
                if s != source and by_source[s]
                and float(np.max(vectors[by_source[s]] @ vectors[i])) >= DETAIL_MATCH
            ]
            missing = [s for s in sources if s not in covered_by]
            if missing:
                candidates.append((len(covered_by), centrality[i], i, covered_by, missing))
        candidates.sort(key=lambda c: (-c[0], -c[1]))
        details, picked = [], []
        for _, _, i, covered_by, missing in candidates:
            if any(float(vectors[i] @ vectors[j]) >= AGREEMENT for j in picked):
                continue
            picked.append(i)
            details.append({"sentence": rows[i][1], "reported_by": sorted(covered_by, key=sources.index),
                            "missing_from": missing,
                            "flagged": (rows[i][0], rows[i][1]) in flagged})
            if len(details) == MAX_DETAILS_PER_THEME:
                break

        themes.append({
            "keywords": keywords(" ".join(rows[i][1] for i in members)),
            "total_sentences": len(members),
            "story_position": median(rows[i][2] for i in members),
            "coverage": coverage,
            "not_covered": not_covered,
            "barely_covered": barely_covered,
            "entries": entries,
            "details": details,
            "points": sorted(points_by_theme.get(int(label), []), key=lambda p: p["story_position"]),
        })

    themes.sort(key=lambda t: t["story_position"])
    for n, theme in enumerate(themes, start=1):
        theme["theme_id"] = n
        for s in theme["not_covered"]:
            result["not_covered_by_source"][s].append(n)
    result["themes"] = themes

    all_points = [p for t in themes for p in t["points"]]
    result["points_summary"] = {
        "total": len(all_points),
        "sentences": len(rows),
        "near_identical_across_outlets": sum(1 for p in all_points if len(p["reported_by"]) > 1),
        "sentences_by_source": {s: totals[s] for s in sources},
    }
    return result


def build_event_digest(event_id: int) -> dict:
    """Load an analyzed event from the database and build its digest."""
    from analysis.framing import get_model
    from analysis.omission import get_kw_model
    from preprocessing.clean import to_sentences
    from storage.db import get_conn

    with get_conn() as conn:
        articles = conn.execute(
            "SELECT id, source, clean_text FROM articles WHERE event_id = %s ORDER BY source, id",
            (event_id,),
        ).fetchall()
        flagged = conn.execute(
            """SELECT a.source, p.sentence FROM sentence_bias_predictions p
               JOIN articles a ON a.id = p.article_id
               WHERE a.event_id = %s AND p.biased = TRUE""",
            (event_id,),
        ).fetchall()
        rewrites = conn.execute(
            """SELECT a.source, r.sentence, r.rewritten_sentence FROM sentence_rewrites r
               JOIN articles a ON a.id = r.article_id WHERE a.event_id = %s""",
            (event_id,),
        ).fetchall()

    def keywords(text: str) -> list[str]:
        found = get_kw_model().extract_keywords(
            text, keyphrase_ngram_range=(1, 2), stop_words="english",
            use_mmr=True, diversity=0.6, top_n=3)
        return [kw for kw, _ in found]

    return build_digest(
        [{"source": a["source"], "sentences": to_sentences(a["clean_text"])} for a in articles],
        embed=lambda sentences: get_model().encode(sentences, show_progress_bar=False),
        keywords=keywords,
        flagged={(r["source"], r["sentence"]) for r in flagged},
        rewrites={(r["source"], r["sentence"]): r["rewritten_sentence"] for r in rewrites},
    )
