import numpy as np
import pytest

from feature_eval.sampling import ActivationBounds, decile_pools, inactive_pool, top_examples

SCORES = np.array([[0.0, 5.0], [1.0, 0.0], [2.0, 0.0], [3.0, 7.0], [4.0, 0.0]])  # (N=5, F=2)


def test_quantile_bounds_are_computed_per_feature():
    bounds = ActivationBounds.from_quantiles(SCORES, activating_top=0.2, inactive_below=0.5)

    assert bounds.activating.tolist() == pytest.approx([3.2, 5.4])
    assert bounds.inactive.tolist() == [2.0, 0.0]


def test_an_example_activates_the_features_whose_bound_it_exceeds():
    bounds = ActivationBounds.from_quantiles(SCORES, activating_top=0.2)

    assert bounds.activating_features(np.array([4.0, 6.0])).tolist() == [0, 1]
    assert bounds.activating_features(np.array([3.0, 6.0])).tolist() == [1]
    assert bounds.activating_features(np.array([3.2, 5.4])).tolist() == []


def test_sparse_bounds_count_any_positive_score_as_activating():
    assert ActivationBounds.sparse(3).activating_features(np.array([0.0, 0.1, -1.0])).tolist() == [
        1
    ]


def test_top_examples_are_the_highest_scores_first():
    assert top_examples(np.array([0.1, 0.9, 0.5, 0.7]), 2).tolist() == [1, 3]


def test_decile_pools_split_the_activating_examples_weakest_first_without_the_excluded():
    rng = np.random.default_rng(0)

    pools = decile_pools(np.arange(20.0), bound=2.5, rng=rng, exclude=[19], n_deciles=4)

    assert [sorted(pool.tolist()) for pool in pools] == [
        [3, 4, 5, 6],
        [7, 8, 9, 10],
        [11, 12, 13, 14],
        [15, 16, 17, 18],
    ]


def test_each_decile_pool_is_shuffled():
    rng = np.random.default_rng(0)

    pools = decile_pools(np.arange(100.0), bound=-1.0, rng=rng)

    assert [sorted(pool.tolist()) for pool in pools] != [pool.tolist() for pool in pools]


def test_the_inactive_pool_holds_the_scores_at_or_below_the_bound_without_the_excluded():
    rng = np.random.default_rng(0)

    pool = inactive_pool(np.array([0.0, 1.0, 1.0, 2.0]), bound=1.0, rng=rng, exclude=[0])

    assert sorted(pool.tolist()) == [1, 2]
