"""
Entity-level sentiment — section 6.4.

Pretrained, used as-is (cardiffnlp/twitter-roberta-base-sentiment-latest).
No fine-tuning here — a pretrained 3-class model is the right call unless
you have thousands of labeled entity-sentiment pairs, which this project
doesn't (the only labeled data BASIL gives you is bias spans, used in 6.7).
"""
import re

_sentiment_pipe = None

POLARITY = {"positive": 1, "neutral": 0, "negative": -1}


def get_pipe():
    global _sentiment_pipe
    if _sentiment_pipe is None:
        from transformers import pipeline  # lazy: keeps torch out of plain imports
        _sentiment_pipe = pipeline(
            "sentiment-analysis",
            model="cardiffnlp/twitter-roberta-base-sentiment-latest",
        )
    return _sentiment_pipe


def _mention_pattern(surfaces) -> re.Pattern:
    """Whole-word, case-sensitive match of any surface form.

    Case-sensitive on purpose: surfaces come from spaCy exactly as written,
    and lowercasing would let 'US' match the pronoun 'us'. Word boundaries
    stop 'US' matching inside 'focus'.
    """
    alternatives = sorted({s for s in surfaces if s}, key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, alternatives)) + r")(?!\w)")


def entity_sentiment(sentences: list[str], entity: str, surfaces=None) -> float | None:
    """
    Average sentiment (-1..1) across every sentence mentioning `entity`
    (or any of its `surfaces`, the spellings used in this article).
    Returns None if the entity isn't mentioned at all — a missing score
    means "not discussed", it should never be silently treated as 0/neutral.
    """
    return entity_sentiment_batch(sentences, {entity: surfaces or [entity]})[entity]


def entity_sentiment_batch(sentences: list[str], entities) -> dict[str, float | None]:
    """
    Score every canonical entity in one article with a single model pass.

    `entities` is either a list of names or {canonical_name: [surface forms]}.
    Each relevant sentence is scored once, however many entities it mentions.
    """
    if not isinstance(entities, dict):
        entities = {e: [e] for e in entities}

    relevant = {}
    for entity, surfaces in entities.items():
        pattern = _mention_pattern(list(surfaces) + [entity])
        relevant[entity] = [i for i, s in enumerate(sentences) if pattern.search(s)]

    needed = sorted({i for indices in relevant.values() for i in indices})
    scores = {}
    if needed:
        outputs = get_pipe()([sentences[i] for i in needed], truncation=True, max_length=512)
        scores = {i: POLARITY[o["label"].lower()] * o["score"] for i, o in zip(needed, outputs)}

    return {
        entity: (sum(scores[i] for i in indices) / len(indices) if indices else None)
        for entity, indices in relevant.items()
    }
