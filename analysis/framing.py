"""
Framing score — section 6.5.

Naively pairing "first sentence mentioning X in article A" with "first
sentence mentioning X in article B" measures topic mismatch, not framing.
Instead: embed every sentence, align each to its most similar counterpart
in the other article, and only keep alignments above a similarity floor.

IMPORTANT interpretation note (carried over from the spec, don't drop this
when you write the report): because this matches each sentence to its
single most-similar counterpart, the score is a LOWER BOUND on framing
divergence, not an unbiased average. Read it as "how different are these
two sources even in their most similar description of this," not as a
complete measure of overall framing difference. Calibrate `threshold` and
validate against BASIL's human bias-span labels (section 7) before treating
the number as meaningful on its own.
"""
import numpy as np
from sentence_transformers import SentenceTransformer, util

_model = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def align_and_score(
    sentences_a: list[str], sentences_b: list[str], threshold: float = 0.5
) -> dict | None:
    """
    Returns None if there's nothing comparable (empty article, or no aligned
    pair clears the similarity floor) — never silently returns 0, since 0
    would misleadingly read as "identical framing."

    Otherwise returns:
        {
          "score": float,              # mean (1 - similarity) over kept alignments — HIGHER = more divergent framing
          "aligned_pairs": [
              {"sentence_a": ..., "sentence_b": ..., "similarity": float},
              ...
          ],
        }
    """
    if not sentences_a or not sentences_b:
        return None

    model = get_model()
    emb_a = model.encode(sentences_a)
    emb_b = model.encode(sentences_b)
    sim_matrix = util.cos_sim(emb_a, emb_b).numpy()

    scores = []
    pairs = []
    for i in range(len(sentences_a)):
        j = int(np.argmax(sim_matrix[i]))
        best_sim = float(sim_matrix[i, j])
        if best_sim >= threshold:
            scores.append(1 - best_sim)
            pairs.append({
                "sentence_a": sentences_a[i],
                "sentence_b": sentences_b[j],
                "similarity": best_sim,
            })

    if not scores:
        return None

    return {
        "score": sum(scores) / len(scores),
        "aligned_pairs": sorted(pairs, key=lambda p: p["similarity"]),  # most-divergent first, for the UI
    }


def align_pairs_strict(
    sentences_a: list[str],
    sentences_b: list[str],
    threshold: float = 0.75,
) -> dict:
    """
    Strict one-to-one greedy sentence alignment for synthetic pair extraction.

    Unlike align_and_score() (which allows many-to-one matches to estimate aggregate
    framing divergence), this function guarantees that no sentence in sentences_b
    is ever assigned to more than one sentence in sentences_a.

    Method:
      1. Computes full pairwise cosine similarity matrix with the shared MiniLM singleton.
      2. Gathers and sorts all candidate (i, j) pairs with similarity >= threshold descending.
      3. Greedily claims pairs (i -> j) only if neither i nor j has been claimed yet.
      4. Tracks dropped sentences that failed the threshold or lost to a closer competitor.

    Returns:
        {
            "pairs": [{"sentence_a": str, "sentence_b": str, "similarity": float}, ...],
            "stats": {
                "total_a": int,
                "total_b": int,
                "matched": int,
                "dropped_a": int,
                "dropped_b": int,
            }
        }
    """
    if not sentences_a or not sentences_b:
        return {
            "pairs": [],
            "stats": {
                "total_a": len(sentences_a or []),
                "total_b": len(sentences_b or []),
                "matched": 0,
                "dropped_a": len(sentences_a or []),
                "dropped_b": len(sentences_b or []),
            },
        }

    model = get_model()
    emb_a = model.encode(sentences_a)
    emb_b = model.encode(sentences_b)
    sim_matrix = util.cos_sim(emb_a, emb_b).numpy()

    candidates = []
    for i in range(len(sentences_a)):
        for j in range(len(sentences_b)):
            sim = float(sim_matrix[i, j])
            if sim >= threshold:
                candidates.append((sim, i, j))

    # Sort all candidates by descending similarity
    candidates.sort(key=lambda x: x[0], reverse=True)

    claimed_a = set()
    claimed_b = set()
    pairs = []

    for sim, i, j in candidates:
        if i not in claimed_a and j not in claimed_b:
            claimed_a.add(i)
            claimed_b.add(j)
            pairs.append({
                "sentence_a": sentences_a[i],
                "sentence_b": sentences_b[j],
                "similarity": round(sim, 4),
            })

    stats = {
        "total_a": len(sentences_a),
        "total_b": len(sentences_b),
        "matched": len(pairs),
        "dropped_a": len(sentences_a) - len(pairs),
        "dropped_b": len(sentences_b) - len(pairs),
    }

    return {"pairs": pairs, "stats": stats}
