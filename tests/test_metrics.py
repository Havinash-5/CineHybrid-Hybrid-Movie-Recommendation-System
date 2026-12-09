import numpy as np
import pytest
from cinehybrid.metrics import ranking_metrics, top_k
from cinehybrid.models import percentile


def test_hand_computed_ranking():
    result = ranking_metrics([1, 9, 3], {1, 3, 5}, 3)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["ndcg"] == pytest.approx(1.5 / (1 + 1 / np.log2(3) + .5))


def test_empty_relevance_and_short_list():
    assert ranking_metrics([1], set(), 5) is None
    assert ranking_metrics([1], {1}, 5)["precision"] == .2


def test_stable_topk_and_mask():
    assert top_k(np.array([2., 2., 1.]), 2, np.array([False, True, True])).tolist() == [1, 2]
    with pytest.raises(ValueError):
        top_k([1], 0)


def test_ties_in_normalization():
    assert percentile([2., 2., 2.]).tolist() == [.5, .5, .5]
    np.testing.assert_allclose(percentile([1, 2, 2, 4]), [0, .5, .5, 1])
