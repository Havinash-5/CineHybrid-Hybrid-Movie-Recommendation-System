"""Binary ranking metrics with explicit fixed-K precision and empty-truth policy."""
import numpy as np


def top_k(scores, k, eligible=None):
    """Rank finite eligible scores descending, resolving ties by ascending index."""
    if k < 1:
        raise ValueError("K must be positive")
    ids = np.arange(len(scores))
    if eligible is not None:
        ids = ids[eligible]
    if not np.isfinite(np.asarray(scores)[ids]).all():
        raise ValueError("Scores must be finite")
    return ids[np.lexsort((ids, -np.asarray(scores)[ids]))[:k]]


def ranking_metrics(recommendations, relevant, k):
    """Compute binary metrics for a unique ranking, or None for empty truth.

    Precision uses requested K even for short lists; callers macro-average the
    returned user metrics and count empty-truth users separately.
    """
    if k < 1:
        raise ValueError("K must be positive")
    relevant = set(relevant)
    if not relevant:
        return None  # Exclude from macro ranking averages; count separately.
    hits = np.array([item in relevant for item in recommendations[:k]], dtype=float)
    ideal = np.sum(1 / np.log2(np.arange(min(k, len(relevant))) + 2))
    return {
        "precision": float(hits.sum() / k),
        "recall": float(hits.sum() / len(relevant)),
        "ndcg": float(np.sum(hits / np.log2(np.arange(len(hits)) + 2)) / ideal),
    }
