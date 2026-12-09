import numpy as np
import pytest
import torch

from cinehybrid.cli import recommend
from cinehybrid.models import Neighborhood, MatrixFactorization, NeuralCF, Hybrid


def bundle(tiny):
    data, context, popularity, content = tiny
    mf = MatrixFactorization(context, factors=4)
    neural = NeuralCF(context, factors=4, hidden=[8], epochs=3)
    hybrid = Hybrid(context, content, mf, neural)
    return {"context": context, "models": {"popularity": popularity, "content": content, "hybrid": hybrid}, "config": {"torch_threads": 1}}


def test_serving_excludes_all_rated_movies(tiny):
    output = recommend(bundle(tiny), user_id=1, k=5)
    assert {r["movie_id"] for r in output["recommendations"]}.isdisjoint({10, 20})
    assert output["returned_k"] == 3


def test_cold_start_genres_initial_and_unknown_id(tiny):
    output = recommend(bundle(tiny), genres=["Action"], initial=[(10, 5)], k=2)
    assert output["model_used"] == "content"
    assert output["recommendations"][0]["movie_id"] == 30
    assert all(r["movie_id"] != 10 for r in output["recommendations"])
    assert recommend(bundle(tiny), user_id=999, k=2)["model_used"] == "popularity"
    with pytest.raises(ValueError):
        recommend(bundle(tiny), initial=[(999, 5)])
    with pytest.raises(ValueError):
        recommend(bundle(tiny), initial=[(10, float('nan'))])
    with pytest.raises(ValueError):
        recommend(bundle(tiny), genres=["Imaginary"])


def test_missing_metadata_and_no_neighbors_are_finite(tiny):
    _, context, popularity, content = tiny
    assert np.isfinite(content.score(2)).all()
    for mode in ("user", "item"):
        model = Neighborhood(context, mode, neighbors=2)
        assert np.isfinite(model.score(0)).all()
        np.testing.assert_allclose(model.score(None), context.fallback(None))


def test_cold_item_does_not_use_random_latent_embedding(tiny):
    _, context, _, _ = tiny
    mf = MatrixFactorization(context, factors=4)
    before = mf.score(0)[4]
    mf.q[4] = 1e6
    assert mf.score(0)[4] == before


def test_mf_cold_user_scoring_matches_bias_predictions(tiny):
    _, context, _, _ = tiny
    mf = MatrixFactorization(context, factors=4)
    mf.bi[:] = [.2, -.3, .4, 100., 100.]
    mf.bu[2] = 100.
    mf.p[2] = 1e6
    expected = np.clip(context.mean + np.array([.2, -.3, .4, 0., 0.]), .5, 5)
    items = np.arange(context.data.shape[1])
    np.testing.assert_allclose(mf.predict(np.full(len(items), 2), items), expected)
    for user in (2, None, -1, 999):
        np.testing.assert_allclose(mf.score(user), expected)


def test_learning_and_seed_reproducibility(tiny):
    _, context, _, _ = tiny
    validation = context.train.copy()
    first = MatrixFactorization(context, factors=4, epochs=8, seed=4).fit(validation)
    second = MatrixFactorization(context, factors=4, epochs=8, seed=4).fit(validation)
    np.testing.assert_array_equal(first.p, second.p)
    assert first.history[-1]["train_rmse"] < first.history[0]["train_rmse"]
    torch.set_num_threads(1)
    neural = NeuralCF(context, factors=4, hidden=[8], epochs=8, lr=.03, seed=4).fit(validation)
    assert neural.history[-1]["train_rmse"] < neural.history[0]["train_rmse"]
    predictions = neural.score(0)
    assert np.isfinite(predictions).all()
    assert ((predictions >= .5) & (predictions <= 5)).all()


def test_hybrid_sparse_and_cold_fallback(tiny):
    data, context, popularity, content = tiny
    hybrid = bundle(tiny)["models"]["hybrid"]
    assert np.isfinite(hybrid.score(0)).all()
    # Complete absence of user history uses content/popularity, without latent scores.
    from cinehybrid.models import percentile
    np.testing.assert_allclose(hybrid.score(None), percentile(popularity.score(None)))
    eligible = np.ones(len(data.movies), dtype=bool)
    eligible[context.seen(0)] = False
    components = [content.score(0), np.ones(5), np.ones(5)]
    assert hybrid.combine(0, components, eligible)[4] == percentile(components[0], eligible)[4]


def test_hybrid_uses_evaluation_candidate_mask(tiny):
    _, context, _, content = tiny
    hybrid = bundle(tiny)["models"]["hybrid"]
    mask = np.array([False, False, False, True, True])
    parts = [content.score(0), hybrid.mf.score(0), hybrid.neural.score(0)]
    expected = hybrid.combine(0, parts, mask)
    np.testing.assert_allclose(hybrid.score(0, eligible=mask), expected)
