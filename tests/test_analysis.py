"""Entity canonicalization and entity-sentiment matching; no models loaded."""
from unittest.mock import patch

from analysis import sentiment
from analysis.ner import canonicalize, canonicalize_across_sources


def person(*names):
    return [(n, "PERSON") for n in names]


def test_unique_short_name_merges_into_full_name():
    canon = canonicalize(person("Barack Obama", "Obama"))
    assert canon[("Obama", "PERSON")] == "Barack Obama"


def test_ambiguous_surname_is_not_merged_into_first_full_name():
    canon = canonicalize(person("Donald Trump", "Ivanka Trump", "Trump"))
    assert canon[("Ivanka Trump", "PERSON")] == "Ivanka Trump"
    assert canon[("Trump", "PERSON")] == "Trump"


def test_ambiguity_does_not_depend_on_order():
    canon = canonicalize(person("Trump", "Donald Trump", "Ivanka Trump"))
    assert canon[("Donald Trump", "PERSON")] == "Donald Trump"
    assert canon[("Ivanka Trump", "PERSON")] == "Ivanka Trump"


def test_generational_suffix_blocks_merge():
    canon = canonicalize(person("Donald Trump", "Donald Trump Jr."))
    assert canon[("Donald Trump Jr.", "PERSON")] == "Donald Trump Jr."


def test_nickname_variants_are_one_person_and_surname_merges():
    # Seen on BASIL event 01c59743 (Mattis resignation).
    canon = canonicalize(person("Mattis", "Jim Mattis", "James Mattis"))
    assert len(set(canon.values())) == 1


def test_compound_ner_error_neither_merges_nor_blocks_merges():
    # spaCy tagged 'Trump and Mattis' as one PERSON on the same event.
    canon = canonicalize(person("Trump", "Trump and Mattis", "Donald J. Trump"))
    assert canon[("Trump", "PERSON")] == "Donald J. Trump"
    assert canon[("Trump and Mattis", "PERSON")] == "Trump and Mattis"


def test_mojibake_possessive_is_stripped():
    canon = canonicalize(person("Donald Trump", "Trump�s"))
    assert canon[("Trump�s", "PERSON")] == "Donald Trump"


def test_inconsistent_spacy_labels_follow_the_event_majority():
    result = canonicalize_across_sources({
        "fox": [("Mattis", "GPE")],
        "hpo": [("Mattis", "GPE")],
        "nyt": [("Mattis", "PERSON")] * 3 + [("Jim Mattis", "PERSON")],
    })
    fox = result["fox"][0]
    assert (fox["entity"], fox["type"]) == ("Jim Mattis", "PERSON")


def test_label_vote_needs_identical_text():
    result = canonicalize_across_sources({
        "a": [("Washington", "GPE")],
        "b": [("George Washington", "PERSON")] * 3,
    })
    assert result["a"][0]["type"] == "GPE"


def test_surfaces_record_each_sources_own_spelling():
    result = canonicalize_across_sources({
        "hpo": person("Donald Trump"),
        "fox": person("Trump", "Trump"),
    })
    fox = result["fox"][0]
    assert fox["entity"] == "Donald Trump" and fox["count"] == 2
    assert fox["surfaces"] == ["Trump"]


class FakePipe:
    def __init__(self):
        self.calls = []

    def __call__(self, sentences, **kwargs):
        self.calls.append(list(sentences))
        return [{"label": "negative" if "bad" in s else "positive", "score": 1.0} for s in sentences]


def test_sentiment_uses_surface_forms_and_one_batched_call():
    pipe = FakePipe()
    sentences = ["Trump made a bad call.", "The senator spoke.", "Trump also did well."]
    with patch.object(sentiment, "get_pipe", return_value=pipe):
        scores = sentiment.entity_sentiment_batch(
            sentences, {"Donald Trump": ["Trump"], "Senate": ["Senate"]})
    assert scores["Donald Trump"] == 0.0          # one negative, one positive
    assert scores["Senate"] is None               # never mentioned: None, not neutral
    assert len(pipe.calls) == 1 and len(pipe.calls[0]) == 2


def test_sentiment_matches_whole_words_case_sensitively():
    pipe = FakePipe()
    sentences = ["Their focus was on us.", "The US economy grew."]
    with patch.object(sentiment, "get_pipe", return_value=pipe):
        scores = sentiment.entity_sentiment_batch(sentences, ["US"])
    assert pipe.calls == [["The US economy grew."]]
    assert scores["US"] == 1.0
