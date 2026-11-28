"""LLM report grounding checks and caching, with a fake model (no Ollama)."""
from rewriting.llm_report import build_evidence, check_report, parse_output, write_report

DIGEST = {
    "sources": ["fox", "hpo", "nyt"],
    "themes": [
        {"keywords": ["resignation"], "points": [
            {"sentence": "Mattis resigned on Thursday.", "reported_by": ["fox", "nyt"], "flagged": False},
            {"sentence": "About 2,000 troops will leave Syria.", "reported_by": ["nyt"], "flagged": True},
        ]},
        {"keywords": ["reaction"], "points": [
            {"sentence": "Senators praised his service.", "reported_by": ["hpo"], "flagged": False},
        ]},
    ],
}

GOOD = """HEADLINE: Defense Secretary Mattis resigns

Defense Secretary Mattis resigned on Thursday [S1]. About 2,000 troops will leave Syria, according to the New York Times [S2].

Senators praised his service [S3]."""


def fake_chat(answer):
    calls = []

    def chat(system, user, model):
        calls.append(user)
        return answer
    chat.calls = calls
    return chat


def test_evidence_is_numbered_with_outlets():
    text, evidence, trimmed = build_evidence(DIGEST)
    assert "[S1] (fox, nyt) Mattis resigned on Thursday." in text
    assert evidence[3]["sources"] == ["hpo"] and not trimmed


def test_grounded_report_passes(tmp_path):
    result = write_report(DIGEST, chat=fake_chat(GOOD), cache_dir=tmp_path)
    assert result["method"] == "local_llm"
    assert result["headline"] == "Defense Secretary Mattis resigns"
    assert len(result["paragraphs"]) == 2
    assert result["checks"]["passed"] and result["checks"]["outlets_not_cited"] == []


def test_problems_are_reported_not_hidden(tmp_path):
    bad = "HEADLINE: x\n\nMattis resigned [S1]. He had 5,000 staff [S9]. Nobody expected it."
    checks = write_report(DIGEST, chat=fake_chat(bad), cache_dir=tmp_path)["checks"]
    assert not checks["passed"]
    assert checks["invalid_citations"] == [9]
    assert checks["unsupported_numbers"] == ["5000"]
    assert checks["uncited_sentences"] == 1
    assert checks["outlets_not_cited"] == ["hpo"]


def test_numbers_match_despite_formatting():
    _, evidence, _ = build_evidence(DIGEST)
    checks = check_report(["Roughly 2000 troops will leave [S2]."], evidence, DIGEST["sources"])
    assert checks["unsupported_numbers"] == []


def test_cached_after_first_write(tmp_path):
    chat = fake_chat(GOOD)
    write_report(DIGEST, chat=chat, cache_dir=tmp_path)
    second = write_report(DIGEST, chat=chat, cache_dir=tmp_path)
    assert second["method"] == "cached_local_llm" and len(chat.calls) == 1


def test_unreachable_model_is_unavailable_not_an_exception(tmp_path):
    def down(*args):
        raise ConnectionError("refused")
    result = write_report(DIGEST, chat=down, cache_dir=tmp_path)
    assert result["method"] == "unavailable" and "ollama pull" in result["message"]


def test_sentences_carry_citations_and_weak_support_marks(tmp_path):
    import numpy as np

    def embed(texts):
        # "troops" claims point one way, everything else another.
        return np.array([[1.0, 0.0] if "troops" in t else [0.0, 1.0] for t in texts])

    answer = ("HEADLINE: x\n\nMattis resigned on Thursday [S1]. "
              "Lawmakers widely criticized the troops decision [S1].")
    result = write_report(DIGEST, chat=fake_chat(answer), embed=embed, cache_dir=tmp_path)
    first, second = result["sentences"][0]
    assert first == {"text": "Mattis resigned on Thursday.", "cites": ["1"], "support": 1.0, "weak": False}
    assert second["weak"] and second["support"] == 0.0
    assert result["checks"]["weakly_supported"] == 1


def test_parse_output_strips_markdown():
    headline, paragraphs = parse_output("HEADLINE: **A title**\n\n## Part\nFirst line\ncontinues [S1].\n\nSecond [S2].")
    assert headline == "A title"
    assert paragraphs == ["Part First line continues [S1].", "Second [S2]."]
