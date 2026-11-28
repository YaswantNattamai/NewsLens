"""Coverage digest logic with fake embeddings and keywords; no models loaded."""
import numpy as np

from analysis.digest import build_digest, edit_segments

TOPICS = ["troops", "letter", "allies", "market"]


def fake_embed(sentences):
    """One axis per topic word plus a private axis per sentence.

    Same-topic sentences then have cosine 1/1.64 = 0.61: similar enough to
    count as reporting the same detail (>= 0.6) but not to be shown merged
    as one shared report (< 0.8). Different topics are orthogonal.
    """
    unique = {text: k for k, text in enumerate(dict.fromkeys(sentences))}
    out = np.zeros((len(sentences), len(TOPICS) + len(unique)))
    for n, s in enumerate(sentences):
        for t, word in enumerate(TOPICS):
            if word in s:
                out[n, t] = 1.0
        out[n, len(TOPICS) + unique[s]] = 0.8  # identical text -> identical vector
    return out


def keywords(text):
    return [w for w in TOPICS if w in text][:3]


def s(topic, n, words="the outlet reported this specific detail about it today"):
    return f"{topic} {n}: {words}."


ARTICLES = [
    {"source": "fox", "sentences": [s("troops", 1), s("troops", 2), s("letter", 1), s("letter", 2)]},
    {"source": "hpo", "sentences": [s("letter", 3), s("letter", 4), s("allies", 1), s("allies", 2)]},
    {"source": "nyt", "sentences": [s("troops", 3), s("letter", 5), s("allies", 3), s("allies", 4)]},
]


def themes_by_keyword(digest):
    return {t["keywords"][0]: t for t in digest["themes"]}


def test_themes_found_and_omission_reported():
    digest = build_digest(ARTICLES, fake_embed, keywords)
    themes = themes_by_keyword(digest)
    assert set(themes) == {"troops", "letter", "allies"}
    assert themes["troops"]["not_covered"] == ["hpo"]
    assert themes["allies"]["not_covered"] == ["fox"]
    assert themes["letter"]["not_covered"] == []
    troops_id = themes["troops"]["theme_id"]
    assert troops_id in digest["not_covered_by_source"]["hpo"]


def test_barely_covered_below_ten_percent():
    long_fox = {"source": "fox", "sentences": [s("troops", n) for n in range(12)] + [s("letter", 9)]}
    digest = build_digest([long_fox] + ARTICLES[1:], fake_embed, keywords)
    letter = themes_by_keyword(digest)["letter"]
    assert letter["barely_covered"] == ["fox"]
    assert "fox" not in letter["not_covered"]


def test_coverage_is_share_of_each_article():
    themes = themes_by_keyword(build_digest(ARTICLES, fake_embed, keywords))
    assert themes["troops"]["coverage"]["fox"] == {"sentences": 2, "share_of_article": 0.5}
    assert themes["troops"]["coverage"]["hpo"]["sentences"] == 0


def test_entries_prefer_unflagged_and_show_edits_for_flagged():
    flagged = {("fox", s("letter", 1)), ("hpo", s("letter", 3)), ("hpo", s("letter", 4))}
    rewrites = {("hpo", s("letter", 3)): s("letter", 3).replace("specific ", "")}
    themes = themes_by_keyword(build_digest(ARTICLES, fake_embed, keywords, flagged, rewrites))
    entries = {src: e for e in themes["letter"]["entries"] for src in e["sources"]}
    assert entries["fox"]["sentence"] == s("letter", 2) and not entries["fox"]["flagged"]
    assert entries["hpo"]["flagged"]
    if entries["hpo"]["sentence"] == s("letter", 3):
        assert {"op": "removed", "text": "specific"} in entries["hpo"]["edits"]


def test_details_missing_from_other_outlets():
    themes = themes_by_keyword(build_digest(ARTICLES, fake_embed, keywords))
    for detail in themes["allies"]["details"]:
        assert "fox" in detail["missing_from"]
        assert "fox" not in detail["reported_by"]


def test_every_sentence_is_in_exactly_one_point():
    digest = build_digest(ARTICLES, fake_embed, keywords)
    points = [p for t in digest["themes"] for p in t["points"]]
    total = sum(len(a["sentences"]) for a in ARTICLES)
    assert sum(p["sentences"] for p in points) == total == digest["points_summary"]["sentences"]
    assert digest["points_summary"]["total"] == len(points)


def test_related_sentences_stay_separate_points():
    # Same topic (cosine 0.61) is not "the same fact": no merging, no omission claims.
    digest = build_digest(ARTICLES, fake_embed, keywords)
    troops = {t["keywords"][0]: t["points"] for t in digest["themes"]}["troops"]
    assert len(troops) == 3
    assert all(len(p["reported_by"]) == 1 and "missing_from" not in p for p in troops)


WIRE = "troops 0: identical wire copy sentence carried by two outlets today."


def test_near_identical_wire_copy_is_shown_once_and_prefers_unflagged():
    articles = [dict(a, sentences=a["sentences"] + [WIRE]) for a in ARTICLES[:2]] + ARTICLES[2:]
    flagged = {("fox", WIRE)}
    digest = build_digest(articles, fake_embed, keywords, flagged)
    wire = [p for t in digest["themes"] for p in t["points"] if p["sentence"] == WIRE]
    assert len(wire) == 1
    assert wire[0]["reported_by"] == ["fox", "hpo"]
    assert wire[0]["source"] == "hpo" and not wire[0]["flagged"]
    assert digest["points_summary"]["near_identical_across_outlets"] == 1


def test_edit_segments():
    assert edit_segments("a bombshell move", "a bombshell move") is None
    assert edit_segments("a bombshell move", "a move") == [
        {"op": "same", "text": "a"}, {"op": "removed", "text": "bombshell"}, {"op": "same", "text": "move"}]
    assert edit_segments("core complaint", "main complaint")[:2] == [
        {"op": "removed", "text": "core"}, {"op": "added", "text": "main"}]


def test_single_source_returns_empty_digest():
    digest = build_digest(ARTICLES[:1], fake_embed, keywords)
    assert digest["themes"] == []
