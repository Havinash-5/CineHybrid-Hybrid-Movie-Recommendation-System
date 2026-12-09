"""Terminal interface: download, train and recommend from saved local models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import torch

from .data import download
from .metrics import top_k


def recommend(bundle, user_id=None, k=10, model_name="hybrid", genres=None, initial=None):
    """Return up to K unseen catalogue movies using original MovieLens IDs.

    Cold users route to content with onboarding input, otherwise popularity.
    Existing-user content input replaces its content profile for this call;
    supplied initial movies are excluded for every model, without retraining.
    """
    if not 1 <= k <= 100:
        raise ValueError("K must be between 1 and 100")
    context, models = bundle["context"], bundle["models"]
    if model_name not in models:
        raise ValueError(f"Model must be one of {list(models)}")
    mapping = {int(raw): index for index, raw in enumerate(context.data.user_ids)}
    user = mapping.get(user_id) if user_id is not None else None
    items = {int(raw): index for index, raw in enumerate(context.data.item_ids)}
    parsed = []
    for movie_id, rating in initial or []:
        if movie_id not in items:
            raise ValueError(f"Unknown movie ID: {movie_id}")
        if not np.isfinite(rating) or not .5 <= rating <= 5:
            raise ValueError("Initial ratings must be finite and in [0.5, 5]")
        parsed.append((items[movie_id], rating))
    # Preferences and initial ratings route all cold arrivals to the content fallback.
    known = context.is_known(user)
    actual_model = model_name
    if not known:
        actual_model = "content" if genres or parsed else "popularity"
    eligible = np.ones(context.data.shape[1], dtype=bool)
    if user is not None:
        # Serving excludes every rating supplied in the dataset, not just training rows.
        eligible[context.data.ratings.loc[context.data.ratings.u == user, "i"].to_numpy()] = False
    if parsed:
        eligible[[item for item, _ in parsed]] = False
    scores = models[actual_model].score(user, genres=genres, initial=parsed, eligible=eligible)
    ranking = top_k(scores, k, eligible)
    reason = "existing_user" if known else ("onboarding_preferences" if genres or parsed else "new_user_popularity")
    return {
        "user_id": user_id, "requested_model": model_name, "model_used": actual_model,
        "strategy": reason, "requested_k": k, "returned_k": len(ranking),
        "recommendations": [
            {"rank": rank, "movie_id": int(context.data.item_ids[item]),
             "title": str(context.data.movies.iloc[item].title),
             "genres": str(context.data.movies.iloc[item].genres), "score": round(float(scores[item]), 6),
             "model": actual_model}
            for rank, item in enumerate(ranking, 1)
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="CineHybrid movie recommendation experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("download", help="Download and fingerprint the official MovieLens Small archive")
    fetch.add_argument("--destination", type=Path, default=Path("data/raw"))
    fetch.add_argument("--archive", type=Path, help="Use an already downloaded official ZIP")
    train = commands.add_parser("train", help="Run reproducible training and evaluation")
    train.add_argument("--data", type=Path, default=Path("data/raw/ml-latest-small"))
    train.add_argument("--config", type=Path, default=Path("configs/default.json"))
    train.add_argument("--output", type=Path, default=Path("artifacts/default"))
    rec = commands.add_parser("recommend", help="Load a trusted local artifact and recommend movies")
    rec.add_argument("--artifact", type=Path, default=Path("artifacts/default/model.pkl"))
    identity = rec.add_mutually_exclusive_group(required=True)
    identity.add_argument("--user", type=int)
    identity.add_argument("--new-user", action="store_true")
    rec.add_argument("--k", type=int, default=10)
    rec.add_argument("--model", default="hybrid")
    rec.add_argument("--genres", nargs="*", default=[])
    rec.add_argument("--rating", action="append", default=[], metavar="MOVIE_ID:RATING")
    rec.add_argument("--json", action="store_true", help="Machine-readable output")
    args = parser.parse_args(argv)
    try:
        if args.command == "download":
            print(download(args.destination, args.archive))
        elif args.command == "train":
            from .pipeline import run
            run(args.data, json.loads(args.config.read_text()), args.output)
        else:
            # Pickle files execute code on load: accept only artifacts you trained/trust.
            with args.artifact.open("rb") as handle:
                bundle = pickle.load(handle)
            torch.set_num_threads(bundle["config"]["torch_threads"])
            initial = []
            for value in args.rating:
                movie_id, rating = value.split(":")
                initial.append((int(movie_id), float(rating)))
            result = recommend(bundle, args.user, args.k, args.model, args.genres, initial)
            if args.json:
                print(json.dumps(result, indent=2))
            else:
                print(f"Strategy: {result['strategy']} | Model: {result['model_used']} | Movies: {result['returned_k']}")
                for movie in result["recommendations"]:
                    print(f"{movie['rank']:>2}. {movie['title']} [{movie['movie_id']}]  score={movie['score']:.4f}")
    except (ValueError, FileNotFoundError, KeyError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
