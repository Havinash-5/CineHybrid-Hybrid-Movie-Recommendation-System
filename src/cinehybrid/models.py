"""Core algorithms implemented with NumPy/SciPy and a PyTorch MLP."""
from __future__ import annotations

import copy
import numpy as np
from scipy import sparse
from scipy.stats import rankdata
import torch
from torch import nn


def unit_rows(x):
    norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    return sparse.diags(1 / np.maximum(norms, 1e-12)) @ x


def percentile(scores, eligible=None):
    """Within-candidate midranks: ties stay tied, constants map to 0.5."""
    scores = np.asarray(scores, dtype=float)
    selected = np.ones(len(scores), dtype=bool) if eligible is None else eligible
    result = np.full(len(scores), .5)
    n = int(selected.sum())
    if n > 1:
        result[selected] = (rankdata(scores[selected], method="average") - 1) / (n - 1)
    return result


class Context:
    """Share training-only statistics and masks across full-catalogue scorers."""
    def __init__(self, data, train):
        self.data = data
        self.train = train
        self.ratings = data.matrix(train)
        self.observed = self.ratings.copy()
        self.observed.data[:] = 1
        self.count_u = np.asarray(self.observed.sum(axis=1)).ravel()
        self.count_i = np.asarray(self.observed.sum(axis=0)).ravel()
        self.mean = float(train.rating.mean())
        self.user_mean = np.divide(np.asarray(self.ratings.sum(axis=1)).ravel(), self.count_u,
                                   out=np.full(data.shape[0], self.mean), where=self.count_u > 0)
        self.item_mean = (np.asarray(self.ratings.sum(axis=0)).ravel() + 10 * self.mean) / (self.count_i + 10)
        self.known_users = self.count_u > 0
        self.known_items = self.count_i > 0

    def fallback(self, user):
        mean = self.user_mean[user] if user is not None and 0 <= user < len(self.user_mean) else self.mean
        return np.clip(mean + self.item_mean - self.mean, .5, 5)

    def seen(self, user):
        if user is None or user < 0 or user >= self.ratings.shape[0]:
            return np.array([], dtype=int)
        return self.ratings[user].indices

    def is_known(self, user):
        return user is not None and 0 <= user < len(self.known_users) and self.known_users[user]


class Popularity:
    """Rank movies by log counts of training ratings at least four stars."""
    rating_scale = False

    def __init__(self, context):
        self.context = context
        likes = context.train.loc[context.train.rating >= 4].groupby("i").size()
        self.values = np.zeros(context.data.shape[1])
        self.values[likes.index.to_numpy()] = np.log1p(likes.to_numpy())

    def score(self, user=None, **kwargs):
        return self.values.copy()


class Content:
    """Use catalogue genre IDF and positive training/onboarding preference profiles."""
    rating_scale = False

    def __init__(self, context, popularity):
        self.context = context
        self.popularity = popularity
        lists = context.data.movies.genres.fillna("").map(lambda x: [g for g in x.split("|") if g and g != "(no genres listed)"])
        self.genres = sorted({g for row in lists for g in row})
        index = {g: j for j, g in enumerate(self.genres)}
        rows, columns = [], []
        for i, genres in enumerate(lists):
            rows.extend([i] * len(genres))
            columns.extend(index[g] for g in genres)
        matrix = sparse.csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(lists), len(index)))
        self.idf = np.log((1 + len(lists)) / (1 + np.asarray(matrix.sum(axis=0)).ravel())) + 1
        self.features = unit_rows(matrix.multiply(self.idf).tocsr()).tocsr()
        weights = context.ratings.copy()
        weights.data = np.maximum(weights.data - 3, 0)
        weights.eliminate_zeros()
        self.profiles = unit_rows(weights @ self.features).tocsr()

    def score(self, user=None, genres=None, initial=None, **kwargs):
        if genres or initial:
            profile = np.zeros(len(self.genres))
            for genre in genres or []:
                if genre not in self.genres:
                    raise ValueError(f"Unknown genre {genre!r}; choose from {self.genres}")
                j = self.genres.index(genre)
                profile[j] += self.idf[j]
            for item, rating in initial or []:
                profile += max(rating - 3, 0) * self.features[item].toarray().ravel()
            norm = np.linalg.norm(profile)
            if norm:
                return np.asarray(self.features @ (profile / norm)).ravel() + 1e-9 * self.popularity.values
        elif self.context.is_known(user) and self.profiles[user].nnz:
            return (self.features @ self.profiles[user].T).toarray().ravel() + 1e-9 * self.popularity.values
        return self.popularity.score(user)


class Neighborhood:
    """Predict stars using positive, overlap-shrunk cosine residual neighbors."""
    rating_scale = True

    def __init__(self, context, mode="user", neighbors=40, shrinkage=10):
        self.context = context
        self.mode = mode
        self.params = dict(mode=mode, neighbors=neighbors, shrinkage=shrinkage)
        residual = context.ratings.copy()
        residual.data -= np.repeat(context.user_mean, np.diff(residual.indptr))
        self.residual = residual
        basis = residual if mode == "user" else residual.T.tocsr()
        mask = context.observed if mode == "user" else context.observed.T.tocsr()
        similarity = (unit_rows(basis) @ unit_rows(basis).T).tocsr()
        overlap = (mask @ mask.T).tocsr()
        overlap.data = np.where(overlap.data >= 2, overlap.data / (overlap.data + shrinkage), 0)
        similarity = similarity.multiply(overlap).tocsr()
        similarity.setdiag(0)
        similarity.eliminate_zeros()
        # Retain strongest positive neighbors per target, avoiding quadratic dense storage.
        row_ids, column_ids, values = [], [], []
        for row in range(similarity.shape[0]):
            start, end = similarity.indptr[row:row + 2]
            v, cols = similarity.data[start:end], similarity.indices[start:end]
            eligible = np.flatnonzero(v > 0)
            chosen = eligible[np.argsort(v[eligible], kind="stable")[-neighbors:]]
            row_ids.extend([row] * len(chosen))
            column_ids.extend(cols[chosen])
            values.extend(v[chosen])
        self.similarity = sparse.csr_matrix((values, (row_ids, column_ids)), shape=similarity.shape)

    def score(self, user=None, **kwargs):
        c = self.context
        if not c.is_known(user):
            return c.fallback(user)
        if self.mode == "user":
            numerator = (self.similarity[user] @ self.residual).toarray().ravel()
            denominator = (self.similarity[user] @ c.observed).toarray().ravel()
        else:
            numerator = (self.residual[user] @ self.similarity.T).toarray().ravel()
            denominator = (c.observed[user] @ self.similarity.T).toarray().ravel()
        prediction = c.fallback(user)
        valid = denominator > 1e-12
        prediction[valid] = c.user_mean[user] + numerator[valid] / denominator[valid]
        return np.clip(prediction, .5, 5)


class MatrixFactorization:
    """Explicit-rating MF; absent entities use only trained biases in every API."""
    rating_scale = True

    def __init__(self, context, factors=32, lr=.02, regularization=.05, epochs=30, seed=42):
        self.context = context
        self.params = dict(factors=factors, lr=lr, regularization=regularization, epochs=epochs, seed=seed)
        rng = np.random.default_rng(seed)
        self.p = rng.normal(0, .1, (context.data.shape[0], factors))
        self.q = rng.normal(0, .1, (context.data.shape[1], factors))
        self.bu = np.zeros(context.data.shape[0])
        self.bi = np.zeros(context.data.shape[1])
        self.history = []

    def predict(self, users, items):
        result = self.context.mean + self.bu[users] + self.bi[items] + np.sum(self.p[users] * self.q[items], axis=1)
        known_u, known_i = self.context.known_users[users], self.context.known_items[items]
        # Never use random untrained embeddings for absent entities.
        result = np.where(known_u & known_i, result,
                          self.context.mean + np.where(known_u, self.bu[users], 0) + np.where(known_i, self.bi[items], 0))
        return np.clip(result, .5, 5)

    def fit(self, validation):
        c, params = self.context, self.params
        u, i, r = (c.train[x].to_numpy() for x in ("u", "i", "rating"))
        rng = np.random.default_rng(params["seed"])
        best, state = np.inf, None
        for epoch in range(params["epochs"]):
            for batch in np.array_split(rng.permutation(len(r)), max(1, int(np.ceil(len(r) / 256)))):
                users, items = u[batch], i[batch]
                old_p, old_q = self.p[users].copy(), self.q[items].copy()
                error = c.mean + self.bu[users] + self.bi[items] + np.sum(old_p * old_q, axis=1) - r[batch]
                # Mini-batch gradient, with per-entity count preconditioning.
                for table, ids, gradient in (
                    (self.p, users, error[:, None] * old_q + params["regularization"] * old_p),
                    (self.q, items, error[:, None] * old_p + params["regularization"] * old_q),
                    (self.bu, users, error + params["regularization"] * self.bu[users]),
                    (self.bi, items, error + params["regularization"] * self.bi[items]),
                ):
                    unique, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
                    gradient_sum = np.zeros((len(unique),) + table.shape[1:])
                    np.add.at(gradient_sum, inverse, gradient)
                    divisor = counts[:, None] if table.ndim == 2 else counts
                    table[unique] -= params["lr"] * gradient_sum / divisor
            training_rmse = float(np.sqrt(np.mean((self.predict(u, i) - r) ** 2)))
            validation_rmse = self.rmse(validation)
            self.history.append({"epoch": epoch + 1, "train_rmse": training_rmse, "validation_rmse": validation_rmse})
            if validation_rmse < best:
                best = validation_rmse
                state = tuple(x.copy() for x in (self.p, self.q, self.bu, self.bi))
        self.p, self.q, self.bu, self.bi = state
        return self

    def rmse(self, frame):
        return float(np.sqrt(np.mean((self.predict(frame.u.to_numpy(), frame.i.to_numpy()) - frame.rating.to_numpy()) ** 2)))

    def score(self, user=None, **kwargs):
        if user is None or not 0 <= user < len(self.context.known_users):
            return np.clip(self.context.mean + np.where(self.context.known_items, self.bi, 0), .5, 5)
        items = np.arange(self.context.data.shape[1])
        return self.predict(np.full(len(items), user), items)


class RatingMLP(nn.Module):
    """Concatenate user/item embeddings and map an MLP output into [0.5, 5]."""
    def __init__(self, users, items, factors, hidden):
        super().__init__()
        self.users = nn.Embedding(users, factors)
        self.items = nn.Embedding(items, factors)
        nn.init.normal_(self.users.weight, std=.05)
        nn.init.normal_(self.items.weight, std=.05)
        layers, previous = [], factors * 2
        for width in hidden:
            layers.extend([nn.Linear(previous, width), nn.ReLU(), nn.Dropout(.1)])
            previous = width
        layers.append(nn.Linear(previous, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, users, items):
        combined = torch.cat([self.users(users), self.items(items)], dim=-1)
        return .5 + 4.5 * torch.sigmoid(self.mlp(combined).squeeze(-1))


class NeuralCF:
    """Fit explicit-rating MSE with Adam and restore the best validation checkpoint."""
    rating_scale = True

    def __init__(self, context, factors=32, hidden=(64, 32), lr=.002, weight_decay=.0001, epochs=25, batch_size=2048, seed=42):
        self.context = context
        self.params = dict(factors=factors, hidden=hidden, lr=lr, weight_decay=weight_decay, epochs=epochs, batch_size=batch_size, seed=seed)
        torch.manual_seed(seed)
        self.network = RatingMLP(*context.data.shape, factors, hidden)
        self.history = []

    def predict(self, users, items):
        self.network.eval()
        result = np.empty(len(users), dtype=float)
        with torch.no_grad():
            for start in range(0, len(users), 16384):
                end = start + 16384
                result[start:end] = self.network(torch.as_tensor(users[start:end], dtype=torch.long),
                                                 torch.as_tensor(items[start:end], dtype=torch.long)).numpy()
        unknown = ~self.context.known_users[users] | ~self.context.known_items[items]
        if unknown.any():
            fallback = self.context.user_mean[users] + self.context.item_mean[items] - self.context.mean
            result[unknown] = np.clip(fallback[unknown], .5, 5)
        return result

    def fit(self, validation):
        torch.manual_seed(self.params["seed"])
        optimizer = torch.optim.Adam(self.network.parameters(), lr=self.params["lr"], weight_decay=self.params["weight_decay"])
        frame = self.context.train
        users, items = (torch.tensor(frame[x].to_numpy(), dtype=torch.long) for x in ("u", "i"))
        targets = torch.tensor(frame.rating.to_numpy(), dtype=torch.float32)
        generator = torch.Generator().manual_seed(self.params["seed"])
        best, state = np.inf, None
        for epoch in range(self.params["epochs"]):
            self.network.train()
            for batch in torch.randperm(len(frame), generator=generator).split(self.params["batch_size"]):
                optimizer.zero_grad()
                loss = nn.functional.mse_loss(self.network(users[batch], items[batch]), targets[batch])
                loss.backward()
                optimizer.step()
            train_rmse = float(np.sqrt(np.mean((self.predict(frame.u.to_numpy(), frame.i.to_numpy()) - frame.rating.to_numpy()) ** 2)))
            val_rmse = float(np.sqrt(np.mean((self.predict(validation.u.to_numpy(), validation.i.to_numpy()) - validation.rating.to_numpy()) ** 2)))
            self.history.append({"epoch": epoch + 1, "train_rmse": train_rmse, "validation_rmse": val_rmse})
            if val_rmse < best:
                best, state = val_rmse, copy.deepcopy(self.network.state_dict())
        self.network.load_state_dict(state)
        self.network.eval()
        return self

    def score(self, user=None, **kwargs):
        if not self.context.is_known(user):
            return self.context.fallback(user)
        items = np.arange(self.context.data.shape[1])
        return self.predict(np.full(len(items), user), items)


class Hybrid:
    """Blend candidate percentiles, promoting content for sparse users/cold items."""
    rating_scale = False

    def __init__(self, context, content, mf, neural, weights=(.25, .5, .25), sparse_history=5):
        self.context, self.content, self.mf, self.neural = context, content, mf, neural
        self.weights = np.array(weights, dtype=float)
        self.sparse_history = sparse_history

    def combine(self, user, parts, eligible):
        normalized = [percentile(part, eligible) for part in parts]
        weights = self.weights.copy()
        count = self.context.count_u[user] if self.context.is_known(user) else 0
        # Smoothly promote content for limited histories, retaining the tuned blend.
        fraction = min(count / (self.sparse_history + 1), 1)
        weights *= fraction
        weights[0] += 1 - fraction
        output = sum(w * x for w, x in zip(weights, normalized))
        # Metadata-only item fallback: never trust untrained latent factors.
        cold_items = ~self.context.known_items
        output[cold_items] = normalized[0][cold_items]
        return output

    def score(self, user=None, genres=None, initial=None, eligible=None, **kwargs):
        content = self.content.score(user, genres=genres, initial=initial)
        if not self.context.is_known(user):
            return percentile(content)
        eligible = np.ones(self.context.data.shape[1], dtype=bool) if eligible is None else eligible.copy()
        eligible[self.context.seen(user)] = False
        if initial:
            eligible[[i for i, _ in initial]] = False
        mf = self.mf.score(user) if self.weights[1] > 0 else np.zeros_like(content)
        neural = self.neural.score(user) if self.weights[2] > 0 else np.zeros_like(content)
        return self.combine(user, [content, mf, neural], eligible)
