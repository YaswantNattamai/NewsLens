"""
Engineered Feature Extraction Module for Bias Classification Ablation.

Extracts a clean, 4-dimensional intrinsic feature vector combining:
1. NER Counts (3-dim): [count(PERSON), count(ORG), count(GPE)] via analysis/ner.py
2. Sentence Sentiment (1-dim): Signed score in [-1.0, 1.0] from cardiffnlp/twitter-roberta-base-sentiment-latest via analysis/sentiment.py

Total dimension: 3 + 1 = 4 dimensions.
Fully self-contained per sentence (no cross-sentence clustering or event dependency).
"""
from __future__ import annotations

import numpy as np
from analysis.ner import extract_entities
from analysis.sentiment import get_pipe, POLARITY

FEATURE_DIM = 4


def extract_ner_features(sentence: str) -> list[float]:
    """
    Returns [count(PERSON), count(ORG), count(GPE)].
    """
    entities = extract_entities(sentence)
    counts = {"PERSON": 0.0, "ORG": 0.0, "GPE": 0.0}
    for _, label in entities:
        if label in counts:
            counts[label] += 1.0
    return [counts["PERSON"], counts["ORG"], counts["GPE"]]


def extract_sentiment_feature(sentence: str) -> float:
    """
    Returns a signed sentiment score in [-1.0, 1.0] computed as
    polarity_sign * confidence from CardiffNLP Twitter-RoBERTa.
    """
    if not sentence.strip():
        return 0.0
    pipe = get_pipe()
    try:
        res = pipe([sentence])[0]
        label = res["label"].lower()
        score = float(res["score"])
        sign = POLARITY.get(label, 0)
        return sign * score
    except Exception:
        return 0.0


def extract_cluster_feature(
    sentence: str,
    cluster_map: dict[str, int] | None = None,
    n_clusters: int = 4,
) -> list[float]:
    """
    Returns a one-hot representation of length n_clusters.
    If cluster_map is None or sentence not found, returns uniform distribution.
    """
    one_hot = [0.0] * n_clusters
    if cluster_map and sentence in cluster_map:
        cid = cluster_map[sentence]
        if 0 <= cid < n_clusters:
            one_hot[cid] = 1.0
            return one_hot

    # Fallback to uniform prior
    return [1.0 / n_clusters] * n_clusters


def extract_feature_vector(
    sentence: str,
    cluster_map: dict[str, int] | None = None,
    n_clusters: int = 4,
    include_cluster: bool = False,
) -> list[float]:
    """
    Combines NER (3) and Sentiment (1) into a 4-dim float vector.
    """
    ner = extract_ner_features(sentence)
    sent = [extract_sentiment_feature(sentence)]
    if include_cluster:
        cluster = extract_cluster_feature(sentence, cluster_map=cluster_map, n_clusters=n_clusters)
        return ner + sent + cluster
    return ner + sent


def extract_features_batch(
    sentences: list[str],
    cluster_map: dict[str, int] | None = None,
    n_clusters: int = 4,
    batch_size: int = 32,
    include_cluster: bool = False,
) -> np.ndarray:
    """
    Efficiently computes 4-dim intrinsic features (NER + Sentiment) for a batch of sentences.
    Processes sentiment via batched pipeline inference for 5-10x speedup.
    """
    dim = FEATURE_DIM + (n_clusters if include_cluster else 0)
    if not sentences:
        return np.empty((0, dim), dtype=np.float32)

    # 1. NER features (3-dim)
    ner_list = [extract_ner_features(s) for s in sentences]

    # 2. Batched sentiment features (1-dim)
    pipe = get_pipe()
    sent_list = []
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i : i + batch_size]
        try:
            preds = pipe(batch, truncation=True, max_length=128)
            for res in preds:
                sign = POLARITY.get(res["label"].lower(), 0)
                sent_list.append([sign * float(res["score"])])
        except Exception:
            sent_list.extend([[0.0]] * len(batch))

    if include_cluster:
        cluster_list = [
            extract_cluster_feature(s, cluster_map=cluster_map, n_clusters=n_clusters)
            for s in sentences
        ]
        fused = [n + s + c for n, s, c in zip(ner_list, sent_list, cluster_list)]
    else:
        fused = [n + s for n, s in zip(ner_list, sent_list)]

    return np.array(fused, dtype=np.float32)
