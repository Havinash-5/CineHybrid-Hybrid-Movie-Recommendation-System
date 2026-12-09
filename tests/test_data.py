import json
from pathlib import Path
import pandas as pd
import numpy as np

from cinehybrid.data import Dataset, chronological_split
from cinehybrid.evaluation import candidate_mask
from cinehybrid.models import Context


def test_zero_sparse_fraction_preserves_training_history():
    config = json.loads(Path("configs/default.json").read_text())
    config.update(cold_user_fraction=0, cold_item_fraction=0, sparse_user_fraction=0, sparse_history=1)
    movies = pd.DataFrame({"movieId": np.arange(10), "title": ["Movie"] * 10, "genres": ["Action"] * 10})
    rows = [(u, i, 4., u * 100 + i, u, i) for u in range(10) for i in range(10)]
    ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp", "u", "i"])
    data = Dataset(movies, ratings, pd.DataFrame(), np.arange(10), np.arange(10))
    split = chronological_split(data, config)
    assert split.sparse_users == set()
    assert split.train.groupby("u").size().to_dict() == {u: 7 for u in range(10)}
    assert len(split.train) + len(split.validation) + len(split.test) == len(ratings)


def test_chronology_entity_exclusion_and_sparse_cap():
    config = json.loads(Path("configs/default.json").read_text())
    config["split_strategy"] = "global"
    movies = pd.DataFrame({"movieId": np.arange(20), "title": ["Movie"] * 20, "genres": ["Action"] * 20})
    rows = [(u, i, 4., u * 20 + i, u, i) for u in range(20) for i in range(20)]
    ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp", "u", "i"])
    data = Dataset(movies, ratings, pd.DataFrame(), np.arange(20), np.arange(20))
    split = chronological_split(data, config)
    assert split.train.timestamp.max() < split.validation.timestamp.min()
    assert split.validation.timestamp.max() < split.test.timestamp.min()
    assert set(split.train.u).isdisjoint(split.cold_users)
    assert set(split.train.i).isdisjoint(split.cold_items)
    assert split.train.loc[split.train.u.isin(split.sparse_users)].groupby("u").size().max() <= config["sparse_history"]
    context = Context(data, split.train)
    user = int(split.train.u.iloc[0])
    mask = candidate_mask(context, split, user)
    assert not mask[ratings.loc[(ratings.u == user) & (ratings.timestamp <= split.validation_end), "i"]].any()
    assert candidate_mask(context, split, next(iter(split.cold_users))).all()


def test_per_user_chronology_and_useful_cohorts():
    config = json.loads(Path("configs/default.json").read_text())
    movies = pd.DataFrame({"movieId": np.arange(30), "title": ["Movie"] * 30, "genres": ["Action"] * 30})
    # Each user rates in a distinct session; global cutoffs would leave no warm users.
    rows = [(u, (j + u) % 30, 4., u * 1000 + j, u, (j + u) % 30) for u in range(30) for j in range(30)]
    ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp", "u", "i"])
    data = Dataset(movies, ratings, pd.DataFrame(), np.arange(30), np.arange(30))
    split = chronological_split(data, config)
    for user in set(split.train.u):
        assert split.train.loc[split.train.u == user].timestamp.max() < split.validation.loc[split.validation.u == user].timestamp.min()
        assert split.validation.loc[split.validation.u == user].timestamp.max() < split.test.loc[split.test.u == user].timestamp.min()
    assert not split.cohort("sparse").empty
    assert set(split.train.u).isdisjoint(split.cold_users)
    assert set(split.train.i).isdisjoint(split.cold_items)
    context = Context(data, split.train)
    for user in set(split.train.u):
        mask = candidate_mask(context, split, user)
        assert not mask[ratings.loc[(ratings.u == user) & (ratings.timestamp <= split.validation_cutoffs[user]), "i"]].any()
