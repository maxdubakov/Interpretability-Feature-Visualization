from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ActivationBounds:
    """Per-feature score bounds, each (n_features,).

    An example activates a feature when its score is above `activating`, and counts as a
    non-activating example when its score is at or below `inactive`.
    """

    activating: np.ndarray
    inactive: np.ndarray

    @classmethod
    def sparse(cls, n_features: int) -> "ActivationBounds":
        """For sparse features (SAE): activating means > 0, non-activating means exactly 0."""
        return cls(np.zeros(n_features), np.zeros(n_features))

    @classmethod
    def from_quantiles(
        cls, scores: np.ndarray, activating_top: float = 0.1, inactive_below: float = 0.5
    ) -> "ActivationBounds":
        """For dense features (CNN channels), whose max is > 0 on nearly every example."""
        return cls(
            np.quantile(scores, 1 - activating_top, axis=0),
            np.quantile(scores, inactive_below, axis=0),
        )

    def activating_features(self, example_scores: np.ndarray) -> np.ndarray:
        """Features that the example with these scores (n_features,) activates."""
        return np.flatnonzero(example_scores > self.activating)


def top_examples(feature_scores: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(feature_scores)[::-1][:k]


def decile_pools(
    feature_scores: np.ndarray,
    bound: float,
    rng: np.random.Generator,
    exclude: Sequence[int] = (),
    n_deciles: int = 10,
) -> list[np.ndarray]:
    """Activating examples in equal deciles by score (0 = weakest), each in random order."""
    candidates = np.setdiff1d(np.flatnonzero(feature_scores > bound), exclude)
    ranked = candidates[np.argsort(feature_scores[candidates])]
    return [rng.permutation(pool) for pool in np.array_split(ranked, n_deciles)]


def inactive_pool(
    feature_scores: np.ndarray, bound: float, rng: np.random.Generator, exclude: Sequence[int] = ()
) -> np.ndarray:
    return rng.permutation(np.setdiff1d(np.flatnonzero(feature_scores <= bound), exclude))
