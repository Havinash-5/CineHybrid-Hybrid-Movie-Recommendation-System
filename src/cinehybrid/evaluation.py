"""Common full-catalog candidates, matched cohorts, and validation-only tuning."""
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd

from .metrics import ranking_metrics, top_k


def candidate_mask(context, split, user, stage="test"):
    eligible = np.ones(context.data.shape[1], dtype=bool)
    if user in split.cold_users:
        return eligible  # New arrival with no historical data supplied.
    cutoffs = split.train_cutoffs if stage == "validation" else split.validation_cutoffs
    end = cutoffs[user]
    known = context.data.ratings
    seen = known.loc[(known.u == user) & (known.timestamp <= end), "i"].to_numpy()
    eligible[seen] = False
    return eligible


def cache_scores(models, users, candidate_masks=None):
    scores, timings = {}, {}
    # Time each forward path separately; hybrids call only components with active weights.
    for name, model in models.items():
        scores[name], timings[name] = {}, []
        for user in users:
            start = perf_counter()
            values = model.score(int(user), eligible=candidate_masks[user] if candidate_masks is not None else None)
            timings[name].append((perf_counter() - start) * 1000)
            scores[name][int(user)] = values
    return scores, timings


def summarize(context, split, frame, score_cache, timings, ks, threshold, cohort):
    results, per_user = [], []
    groups = dict(tuple(frame.groupby("u")))
    for name, scores in score_cache.items():
        for k in ks:
            metric_rows, recommended, popularities = [], set(), []
            for user, group in groups.items():
                mask = candidate_mask(context, split, user)
                ranking = top_k(scores[user], k, mask)
                truth = set(group.loc[group.rating >= threshold, "i"])
                values = ranking_metrics(ranking, truth, k)
                if values is not None:
                    metric_rows.append(values)
                    per_user.append({"cohort": cohort, "model": name, "k": k, "user_index": int(user), **values})
                recommended.update(ranking)
                popularities.extend(context.count_i[ranking].tolist())
            average = {metric: float(np.mean([row[metric] for row in metric_rows])) if metric_rows else None
                       for metric in ("precision", "recall", "ndcg")}
            latency = timings[name]
            results.append({"cohort": cohort, "model": name, "k": k, **average,
                            "users": len(groups), "ranking_users": len(metric_rows),
                            "users_without_relevant": len(groups) - len(metric_rows),
                            "catalogue_coverage": len(recommended) / context.data.shape[1],
                            "mean_recommended_train_count": float(np.mean(popularities)) if popularities else None,
                            "mean_latency_ms": float(np.mean(latency)) if latency else None,
                            "p95_latency_ms": float(np.percentile(latency, 95)) if latency else None})
    return results, per_user


def rating_errors(models, frame, cohort):
    rows = []
    for name, model in models.items():
        if not model.rating_scale or frame.empty:
            continue
        if hasattr(model, "predict"):
            prediction = model.predict(frame.u.to_numpy(), frame.i.to_numpy())
        else:
            cache = {u: model.score(int(u)) for u in frame.u.unique()}
            prediction = np.array([cache[u][i] for u, i in zip(frame.u, frame.i)])
        error = prediction - frame.rating.to_numpy()
        rows.append({"cohort": cohort, "model": name, "ratings": len(frame),
                     "mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.mean(error ** 2)))})
    return rows


def tune_hybrid(context, split, model, validation_scores, step=.25, ablation=False, threshold=4.0):
    frame = split.cohort("warm", split.validation)
    if frame.empty:
        raise ValueError("No warm validation interactions; choose different split fractions")
    groups = dict(tuple(frame.groupby("u")))
    masks = {u: candidate_mask(context, split, u, "validation") for u in groups}
    truth = {u: set(g.loc[g.rating >= threshold, "i"]) for u, g in groups.items()}
    divisions = int(round(1 / step))
    if divisions < 1 or not np.isclose(divisions * step, 1):
        raise ValueError("Hybrid weight step must divide 1")
    rows, best_score, best_weights = [], -1, None
    for a, b in product(range(divisions + 1), repeat=2):
        c = divisions - a - b
        if c < 0 or (ablation and c != 0):
            continue
        weights = np.array([a, b, c], dtype=float) / divisions
        model.weights = weights
        scores = []
        for user in groups:
            parts = [validation_scores[name][user] for name in ("content", "mf", "neural")]
            blended = model.combine(user, parts, masks[user])
            result = ranking_metrics(top_k(blended, 10, masks[user]), truth[user], 10)
            if result is not None:
                scores.append(result["ndcg"])
        ndcg = float(np.mean(scores)) if scores else 0
        rows.append({"variant": "without_neural" if ablation else "full", "content": weights[0],
                     "mf": weights[1], "neural": weights[2], "validation_ndcg10": ndcg})
        if ndcg > best_score:
            best_score, best_weights = ndcg, weights.copy()
    model.weights = best_weights
    return rows
