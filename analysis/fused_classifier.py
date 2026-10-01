"""Inference for complete custom classifier checkpoints exported by our notebooks."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer


class FusedBiasClassifier(nn.Module):
    def __init__(self, config, feature_dim):
        super().__init__()
        self.encoder = AutoModel.from_config(config)
        self.classifier = nn.Sequential(
            nn.Linear(config.hidden_size + feature_dim, 256), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(256, 2),
        )

    def forward(self, input_ids, attention_mask, features):
        encoded = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(torch.cat([encoded.last_hidden_state[:, 0, :], features], dim=-1))


def load_custom_classifier(model_dir):
    directory = Path(model_dir)
    metadata = json.loads((directory / "feature_config.json").read_text(encoding="utf-8"))
    dimension = metadata["feature_dim"]
    expected = ["ner_person", "ner_org", "ner_gpe", "sentiment_polarity"]
    if dimension == 8:
        expected += [f"cluster_{i}" for i in range(4)]
    if dimension not in (4, 8) or metadata.get("features") != expected:
        raise ValueError("Unsupported classifier feature order/dimension")
    if metadata.get("feature_standardization") != "none":
        raise ValueError("This loader requires an unstandardized notebook checkpoint")
    if metadata.get("variant") not in ("text_only", "fused"):
        raise ValueError("Unknown classifier variant")
    weights = (directory / metadata["model_file"]).resolve()
    if weights.parent != directory.resolve():
        raise ValueError("Model weights must be inside the checkpoint folder")
    model = FusedBiasClassifier(AutoConfig.from_pretrained(directory, local_files_only=True), dimension)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    model.feature_metadata = metadata
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    return tokenizer, model


def notebook_features(sentences, metadata, event_sentences=None):
    """Reproduce raw spaCy counts, sentiment, and event-local cluster IDs."""
    dimension = metadata["feature_dim"]
    if metadata["variant"] == "text_only":
        return np.zeros((len(sentences), dimension), dtype=np.float32)
    from preprocessing.clean import get_nlp
    from analysis.sentiment import get_pipe

    counts = []
    for doc in get_nlp().pipe(sentences, batch_size=64):
        counts.append([sum(ent.label_ == label for ent in doc.ents) for label in ("PERSON", "ORG", "GPE")])
    sentiment = []
    polarity = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
    for start in range(0, len(sentences), 64):
        for result in get_pipe()(sentences[start:start + 64], truncation=True, max_length=128):
            sentiment.append(polarity[result["label"].lower()] * float(result["score"]))
    if len(sentiment) != len(sentences):
        raise ValueError("Sentiment output count does not match sentence count")
    values = [count + [score] for count, score in zip(counts, sentiment)]
    if dimension == 8:
        if event_sentences is None:
            raise ValueError("8-feature fused inference requires all event sentences, in source order")
        context = list(event_sentences)
        if not context or any(sentence not in context for sentence in sentences):
            raise ValueError("Prediction sentences must be present in the event context")
        n_clusters = metadata.get("cluster_count", 4)
        if n_clusters != 4:
            raise ValueError("8-feature checkpoint requires four clusters")
        if len(context) < n_clusters:
            labels = [i % n_clusters for i in range(len(context))]
        else:
            from analysis.framing import get_model
            from sklearn.cluster import KMeans
            embeddings = get_model().encode(context, show_progress_bar=False)
            embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9)
            labels = KMeans(n_clusters=4, random_state=metadata.get("cluster_seed", 42),
                            n_init=metadata.get("cluster_n_init", "auto")).fit(embeddings).labels_
        # Match the notebook's mapping behavior for duplicate sentence text.
        cluster_map = dict(zip(context, labels))
        for sentence, row in zip(sentences, values):
            row.extend(float(i == cluster_map[sentence]) for i in range(4))
    features = np.asarray(values, dtype=np.float32).reshape(len(sentences), dimension)
    if not np.isfinite(features).all():
        raise ValueError("Classifier features contain NaN/Inf")
    return features
