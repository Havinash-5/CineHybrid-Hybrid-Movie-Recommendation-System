"""Validated data loading, explicit IDs, and chronological experiments."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import ssl
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from scipy import sparse

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def download(destination: Path, archive: Path | None = None) -> Path:
    """Download over verified TLS; extract only expected flat dataset members."""
    destination.mkdir(parents=True, exist_ok=True)
    archive = archive or destination / "ml-latest-small.zip"
    if not archive.exists():
        temporary = archive.with_suffix(".part")
        try:
            with urllib.request.urlopen(URL, timeout=120, context=ssl.create_default_context()) as response:
                temporary.write_bytes(response.read())
            temporary.replace(archive)
        finally:
            temporary.unlink(missing_ok=True)
    target = destination / "ml-latest-small"
    target.mkdir(exist_ok=True)
    allowed = {"ratings.csv", "movies.csv", "tags.csv", "links.csv", "README.txt"}
    with zipfile.ZipFile(archive) as zipped:
        for name in allowed:
            member = f"ml-latest-small/{name}"
            (target / name).write_bytes(zipped.read(member))
    manifest = {
        "source": URL,
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "files": {name: hashlib.sha256((target / name).read_bytes()).hexdigest() for name in sorted(allowed)},
        "version": "ml-latest-small; inspect bundled README.txt for release date",
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return target


@dataclass
class Dataset:
    movies: pd.DataFrame
    ratings: pd.DataFrame
    tags: pd.DataFrame
    user_ids: np.ndarray
    item_ids: np.ndarray

    @classmethod
    def load(cls, directory: Path) -> "Dataset":
        movies = pd.read_csv(directory / "movies.csv").sort_values("movieId").reset_index(drop=True)
        ratings = pd.read_csv(directory / "ratings.csv")
        tags = pd.read_csv(directory / "tags.csv")
        if movies.empty or ratings.empty:
            raise ValueError("Movies and ratings must be non-empty")
        if movies.movieId.duplicated().any() or ratings.duplicated(["userId", "movieId"]).any():
            raise ValueError("Duplicate movie IDs or user/movie interactions")
        if ratings.isna().any().any() or movies.movieId.isna().any():
            raise ValueError("Missing rating fields or movie IDs")
        if not ratings.rating.between(0.5, 5).all() or not np.isfinite(ratings.rating).all():
            raise ValueError("Ratings must be finite and in [0.5, 5]")
        if not (ratings.timestamp >= 0).all():
            raise ValueError("Timestamps must be nonnegative")
        if not ratings.movieId.isin(movies.movieId).all() or not tags.movieId.isin(movies.movieId).all():
            raise ValueError("Interaction references unknown metadata")
        users = np.sort(ratings.userId.unique())
        items = movies.movieId.to_numpy()
        ratings["u"] = ratings.userId.map({x: i for i, x in enumerate(users)})
        ratings["i"] = ratings.movieId.map({x: i for i, x in enumerate(items)})
        return cls(movies, ratings, tags, users, items)

    @property
    def shape(self):
        return len(self.user_ids), len(self.item_ids)

    def matrix(self, frame):
        return sparse.csr_matrix((frame.rating, (frame.u, frame.i)), shape=self.shape)

    def summary(self):
        count = self.ratings.groupby("movieId").size().reindex(self.item_ids, fill_value=0)
        return {
            "users": self.shape[0], "movies": self.shape[1], "ratings": len(self.ratings),
            "tags": len(self.tags), "density": len(self.ratings) / np.prod(self.shape),
            "ratings_distribution": self.ratings.rating.value_counts().sort_index().to_dict(),
            "popularity_quantiles": count.quantile([0, .25, .5, .75, .9, .99, 1]).to_dict(),
            "missing_titles": int(self.movies.title.isna().sum()),
            "missing_genres": int((self.movies.genres.isna() | self.movies.genres.eq("(no genres listed)")).sum()),
            "movies_without_tags": int((~self.movies.movieId.isin(self.tags.movieId)).sum()),
            "first_rating_utc": pd.to_datetime(self.ratings.timestamp.min(), unit="s", utc=True).isoformat(),
            "last_rating_utc": pd.to_datetime(self.ratings.timestamp.max(), unit="s", utc=True).isoformat(),
        }


@dataclass
class Split:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    cold_users: set
    cold_items: set
    sparse_users: set
    train_end: int
    validation_end: int
    train_cutoffs: dict
    validation_cutoffs: dict
    strategy: str

    def cohort(self, name: str, frame=None):
        frame = self.test if frame is None else frame
        known_users = set(self.train.u)
        known_items = set(self.train.i)
        if name == "warm":
            mask = frame.u.isin(known_users) & frame.i.isin(known_items)
        elif name == "sparse":
            mask = frame.u.isin(self.sparse_users & known_users) & frame.i.isin(known_items)
        elif name == "new_users":
            mask = frame.u.isin(self.cold_users) & frame.i.isin(known_items)
        elif name == "unseen_movies":
            mask = frame.u.isin(known_users) & frame.i.isin(self.cold_items)
        else:
            raise ValueError(name)
        return frame.loc[mask].copy()


def chronological_split(data: Dataset, config: dict) -> Split:
    """Split tied timestamps together, hold out entities, then cap sparse histories.

    Cohort sizes are fractions rounded down; a zero sparse fraction disables caps.
    Per-user chronology is the default and does not impose a shared calendar cutoff.
    """
    ratings = data.ratings.sort_values(["timestamp", "userId", "movieId"])
    a, b = config["train_fraction"], config["validation_fraction"]
    if not 0 < a < a + b < 1:
        raise ValueError("Invalid split fractions")
    # Timestamp boundaries prevent equal timestamps from crossing partitions.
    train_end = int(ratings.timestamp.quantile(a, interpolation="lower"))
    validation_end = int(ratings.timestamp.quantile(a + b, interpolation="lower"))
    rng = np.random.default_rng(config["seed"])
    n_users, n_items = data.shape
    cold_users = set(rng.choice(n_users, int(n_users * config["cold_user_fraction"]), replace=False).tolist())
    cold_items = set(rng.choice(n_items, int(n_items * config["cold_item_fraction"]), replace=False).tolist())
    strategy = config.get("split_strategy", "per_user")
    if strategy == "global":
        train_cutoffs = {int(u): train_end for u in ratings.u.unique()}
        validation_cutoffs = {int(u): validation_end for u in ratings.u.unique()}
    elif strategy == "per_user":
        train_cutoffs = ratings.groupby("u").timestamp.quantile(a, interpolation="lower").astype(int).to_dict()
        validation_cutoffs = ratings.groupby("u").timestamp.quantile(a + b, interpolation="lower").astype(int).to_dict()
    else:
        raise ValueError("split_strategy must be per_user or global")
    train_mask = ratings.timestamp <= ratings.u.map(train_cutoffs)
    validation_mask = (ratings.timestamp > ratings.u.map(train_cutoffs)) & (ratings.timestamp <= ratings.u.map(validation_cutoffs))
    test_mask = ratings.timestamp > ratings.u.map(validation_cutoffs)
    train = ratings.loc[train_mask & ~ratings.u.isin(cold_users) & ~ratings.i.isin(cold_items)].copy()
    available = np.array(sorted(set(train.u)))
    sparse_users = set(rng.choice(available, int(len(available) * config["sparse_user_fraction"]), replace=False).tolist())
    # Controlled sparse histories for a measurable cohort. All models see the same rows.
    keep = train.loc[train.u.isin(sparse_users)].groupby("u").tail(config["sparse_history"]).index
    train = train.loc[~train.u.isin(sparse_users) | train.index.isin(keep)]
    return Split(train, ratings.loc[validation_mask].copy(), ratings.loc[test_mask].copy(), cold_users, cold_items,
                 sparse_users, train_end, validation_end, train_cutoffs, validation_cutoffs, strategy)
