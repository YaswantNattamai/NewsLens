"""Same-story selection for live search, with fake embeddings (no network, no model)."""
from unittest.mock import patch

import numpy as np

from ingestion import live_loader
from ingestion.live_loader import LiveArticle


def article(name, story):
    return LiveArticle(source=name, url=f"https://{name}.example", raw_text=story, domain=f"{name}.example", lean="unknown")


class FakeModel:
    AXES = {"mattis": 0, "nvidia": 1, "hack": 2}

    def encode(self, texts, **kwargs):
        out = np.zeros((len(texts), 4))
        for n, t in enumerate(texts):
            out[n, self.AXES[t.split()[0]]] = 1.0
            out[n, 3] = 0.3  # shared "news article" direction: unrelated pairs ~0.08
        return out


def run(articles):
    with patch("analysis.framing.get_model", return_value=FakeModel()):
        return live_loader._same_story(articles)


def test_keeps_largest_same_story_group_in_original_order():
    arts = [article("a", "nvidia x"), article("b", "mattis y"), article("c", "hack z"),
            article("d", "mattis w"), article("e", "mattis v")]
    assert [a.source for a in run(arts)] == ["b", "d", "e"]


def test_all_different_stories_leaves_one_article():
    arts = [article("a", "nvidia x"), article("b", "mattis y"), article("c", "hack z")]
    assert len(run(arts)) == 1
