"""One command to train, tune, evaluate, plot and save an inspectable run."""
from __future__ import annotations

import json
import os
from pathlib import Path
import pickle
import platform
import random
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import torch

from .data import Dataset, chronological_split
from .models import Context, Popularity, Content, Neighborhood, MatrixFactorization, NeuralCF, Hybrid
from .evaluation import cache_scores, summarize, rating_errors, tune_hybrid, candidate_mask


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x), allow_nan=False) + "\n")


def run(data_dir: Path, config: dict, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.set_num_threads(config["torch_threads"])
    torch.use_deterministic_algorithms(True)
    start = perf_counter()
    data = Dataset.load(data_dir)
    split = chronological_split(data, config)
    context = Context(data, split.train)
    validation = split.cohort("warm", split.validation)
    if validation.empty:
        raise ValueError("Validation contains no known users/items")
    print(f"Loaded {len(data.ratings):,} ratings. Training {len(split.train):,}; warm validation {len(validation):,}.", flush=True)
    save_json(output / "config.json", config)
    save_json(output / "dataset_summary.json", data.summary())
    manifest = data_dir.parent / "manifest.json"
    if manifest.exists():
        (output / "dataset_manifest.json").write_text(manifest.read_text())
    save_json(output / "environment.json", {
        "python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
        "pandas": pd.__version__, "scipy": scipy.__version__, "torch": torch.__version__,
        "threads": config["torch_threads"], "cpu_count": os.cpu_count(),
    })
    sparse_users = sorted(split.sparse_users)
    save_json(output / "split.json", {
        "strategy": split.strategy,
        "global_train_quantile_utc": pd.to_datetime(split.train_end, unit="s", utc=True).isoformat(),
        "global_validation_quantile_utc": pd.to_datetime(split.validation_end, unit="s", utc=True).isoformat(),
        "train_cutoffs_by_user_index": split.train_cutoffs,
        "validation_cutoffs_by_user_index": split.validation_cutoffs,
        "train_rows": len(split.train), "validation_rows": len(split.validation), "test_rows": len(split.test),
        "cold_user_ids": data.user_ids[sorted(split.cold_users)].tolist(),
        "cold_movie_ids": data.item_ids[sorted(split.cold_items)].tolist(),
        "sparse_user_ids": data.user_ids[sparse_users].tolist(),
        "sparse_train_counts": context.count_u[sparse_users].astype(int).tolist(),
    })
    for name, frame in (("train", split.train), ("validation", split.validation), ("test", split.test)):
        frame.to_csv(output / f"{name}_interactions.csv", index=False)
    trials, train_times, models = [], {}, {}
    for name, constructor in (("popularity", lambda: Popularity(context)),
                              ("content", lambda: Content(context, models["popularity"]))):
        tick = perf_counter()
        models[name] = constructor()
        train_times[name] = perf_counter() - tick
    for mode in ("user", "item"):
        best, best_model = np.inf, None
        for params in config["cf_trials"]:
            tick = perf_counter()
            model = Neighborhood(context, mode, **params)
            elapsed = perf_counter() - tick
            error = rating_errors({mode: model}, validation, "validation")[0]["rmse"]
            trials.append({"model": f"{mode}_cf", **params, "validation_rmse": error, "training_seconds": elapsed})
            if error < best:
                best, best_model = error, model
                train_times[f"{mode}_cf"] = elapsed
        models[f"{mode}_cf"] = best_model
        print(f"Selected {mode}-CF: validation RMSE {best:.4f}", flush=True)
    best, best_model = np.inf, None
    for params in config["mf_trials"]:
        tick = perf_counter()
        model = MatrixFactorization(context, **params, seed=config["seed"]).fit(validation)
        elapsed, error = perf_counter() - tick, model.rmse(validation)
        trials.append({"model": "mf", **params, "validation_rmse": error, "training_seconds": elapsed})
        if error < best:
            best, best_model, train_times["mf"] = error, model, elapsed
        print(f"MF {params['factors']} factors: validation RMSE {error:.4f}", flush=True)
    models["mf"] = best_model
    tick = perf_counter()
    models["neural"] = NeuralCF(context, **config["neural"], seed=config["seed"]).fit(validation)
    train_times["neural"] = perf_counter() - tick
    print("Neural model trained; tuning hybrid weights on validation NDCG@10.", flush=True)
    validation_scores, _ = cache_scores({n: models[n] for n in ("content", "mf", "neural")}, sorted(validation.u.unique()))
    models["hybrid"] = Hybrid(context, models["content"], models["mf"], models["neural"], sparse_history=config["sparse_history"])
    tick = perf_counter()
    weight_trials = tune_hybrid(context, split, models["hybrid"], validation_scores, config["hybrid_weight_step"], threshold=config["relevance_threshold"])
    train_times["hybrid"] = perf_counter() - tick
    models["hybrid_without_neural"] = Hybrid(context, models["content"], models["mf"], models["neural"], sparse_history=config["sparse_history"])
    tick = perf_counter()
    weight_trials += tune_hybrid(context, split, models["hybrid_without_neural"], validation_scores,
                                config["hybrid_weight_step"], ablation=True, threshold=config["relevance_threshold"])
    train_times["hybrid_without_neural"] = perf_counter() - tick
    cohorts = {name: split.cohort(name) for name in ("warm", "sparse", "new_users", "unseen_movies")}
    users = sorted(set().union(*(set(frame.u) for frame in cohorts.values())))
    print(f"Evaluating {len(models)} models on {len(users)} held-out users and the full {data.shape[1]:,}-movie catalogue.", flush=True)
    masks = {user: candidate_mask(context, split, user) for user in users}
    scores, timings = cache_scores(models, users, masks)
    rows, per_user_rows, errors = [], [], []
    for name, frame in cohorts.items():
        result, detail = summarize(context, split, frame, scores, timings, config["ks"], config["relevance_threshold"], name)
        rows.extend(result)
        per_user_rows.extend(detail)
        errors.extend(rating_errors(models, frame, name))
    table = pd.DataFrame(rows)
    table["training_seconds"] = table.model.map(train_times)
    table.to_csv(output / "ranking_metrics.csv", index=False)
    pd.DataFrame(per_user_rows).to_csv(output / "per_user_metrics.csv", index=False)
    pd.DataFrame(errors).to_csv(output / "rating_metrics.csv", index=False)
    pd.DataFrame(trials).to_csv(output / "hyperparameter_trials.csv", index=False)
    pd.DataFrame(weight_trials).to_csv(output / "hybrid_weight_trials.csv", index=False)
    for name in ("mf", "neural"):
        history = pd.DataFrame(models[name].history)
        history.to_csv(output / f"{name}_learning_curve.csv", index=False)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(history.epoch, history.train_rmse, label="Training RMSE")
        ax.plot(history.epoch, history.validation_rmse, label="Validation RMSE")
        ax.set(xlabel="Epoch", ylabel="RMSE (stars)", title=f"{name.upper()} learning curve")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / f"{name}_learning_curve.png", dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    data.ratings.rating.value_counts().sort_index().plot.bar(ax=axes[0], color="#2563eb")
    axes[0].set(title="Rating distribution", xlabel="Stars", ylabel="Interactions")
    popularity = np.sort(context.count_i)[::-1]
    axes[1].plot(np.arange(1, len(popularity) + 1), popularity)
    axes[1].set(xscale="log", yscale="log", title="Training popularity (log scale)", xlabel="Movie rank", ylabel="Ratings")
    fig.tight_layout()
    fig.savefig(output / "dataset_analysis.png", dpi=160)
    plt.close(fig)
    selected = table.loc[(table.cohort == "warm") & (table.k == 10)]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(selected.model, selected.ndcg, color="#2563eb")
    ax.set(ylabel="NDCG@10", title="Warm-user ranking on chronological test data")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(output / "model_comparison.png", dpi=160)
    plt.close(fig)
    bundle = {"models": models, "context": context, "config": config, "split": split}
    with (output / "model.pkl").open("wb") as handle:
        pickle.dump(bundle, handle, protocol=pickle.HIGHEST_PROTOCOL)
    # Human-readable hard examples make failure analysis reproducible.
    failures = pd.DataFrame(per_user_rows)
    failures = failures.loc[(failures.model == "hybrid") & (failures.k == 10)].sort_values(["ndcg", "user_index"])
    failures = failures.groupby("cohort", group_keys=False).head(5).copy()
    failures["user_id"] = data.user_ids[failures.user_index.to_numpy()]
    failures.to_csv(output / "failure_cases.csv", index=False)
    from .metrics import top_k
    examples = []
    for row in failures.itertuples():
        user = row.user_index
        frame = cohorts[row.cohort]
        truth = frame.loc[(frame.u == user) & (frame.rating >= config["relevance_threshold"]), "i"]
        ranking = top_k(scores["hybrid"][user], 10, masks[user])
        examples.append({"cohort": row.cohort, "user_id": int(row.user_id), "ndcg10": row.ndcg,
                         "recommended_titles": data.movies.iloc[ranking].title.tolist(),
                         "relevant_titles": data.movies.iloc[truth.to_numpy()].title.tolist()})
    save_json(output / "failure_examples.json", examples)
    report_results(output, table, pd.DataFrame(errors), data.summary(), models)
    save_json(output / "selected_models.json", {
        "user_cf": models["user_cf"].params, "item_cf": models["item_cf"].params,
        "mf": models["mf"].params, "neural": models["neural"].params,
        "hybrid_weights": models["hybrid"].weights.tolist(),
        "ablation_weights": models["hybrid_without_neural"].weights.tolist(),
        "training_seconds": train_times,
        "total_seconds": perf_counter() - start,
    })
    print(f"Completed in {perf_counter() - start:.1f}s. Results and saved models: {output}", flush=True)
    return bundle


def markdown_table(frame):
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in row) + " |")
    return "\n".join(lines)


def report_results(output, table, errors, summary, models):
    parts = ["# Measured experimental results", "Generated by `cinehybrid train`; no hand-entered performance claims.",
             f"Dataset: {summary['users']} users, {summary['movies']} movies, {summary['ratings']} ratings; density {summary['density']:.6f}.",
             f"Hybrid weights (content, MF, neural): {models['hybrid'].weights.tolist()}.",
             f"Ablation weights: {models['hybrid_without_neural'].weights.tolist()}."]
    for name in table.cohort.unique():
        parts += [f"## {name}", markdown_table(table.loc[table.cohort == name, ["model", "k", "precision", "recall", "ndcg", "catalogue_coverage", "ranking_users", "users_without_relevant"]])]
    parts += ["## Rating prediction", markdown_table(errors), "## Runtime",
              markdown_table(table.loc[(table.cohort == "warm") & (table.k == 10), ["model", "training_seconds", "mean_latency_ms", "p95_latency_ms"]]),
              "Hybrid training time is blend tuning only. Selected component fit times appear above and in selected_models.json; CF/MF trial fit times and hybrid weight scores appear in their trial CSVs. Total run time in selected_models.json includes loading, fitting, tuning, evaluation, plots and model serialization, ending just before that JSON is written. Latency is a single forward pass per evaluated user, including scoring the whole catalogue but excluding sorting, I/O and model loading. Hybrids skip latent components with zero weight. Cohort tables reuse the latency over the union of evaluated users."]
    warm = table.loc[(table.cohort == "warm") & (table.k == 10)].set_index("model")
    hybrid = warm.loc["hybrid", "ndcg"]
    strongest = warm.loc[["content", "mf", "neural"], "ndcg"].idxmax()
    parts += ["## Observed conclusion", f"Warm-user hybrid NDCG@10 = {hybrid:.4f}; strongest component ({strongest}) = {warm.loc[strongest, 'ndcg']:.4f}. Difference = {hybrid - warm.loc[strongest, 'ndcg']:.4f}. This is descriptive evidence from one split, not a statistical significance claim."]
    (output / "results.md").write_text("\n\n".join(parts) + "\n")
