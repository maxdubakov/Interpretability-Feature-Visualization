from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ActivationBounds:
    activating: np.ndarray  # (F,), an example activates a feature when its score is above this
    inactive: np.ndarray  # (F,), an example is non-activating when its score is at or below this

    @classmethod
    def sparse(cls, n_features: int) -> "ActivationBounds":
        return cls(np.zeros(n_features), np.zeros(n_features))

    # For CNN channels, whose spatial max is above 0 on nearly every example.
    @classmethod
    def from_quantiles(
        cls, scores: np.ndarray, activating_top: float = 0.1, inactive_below: float = 0.5
    ) -> "ActivationBounds":
        return cls(
            np.quantile(scores, 1 - activating_top, axis=0),  # (N, F) -> (F,)
            np.quantile(scores, inactive_below, axis=0),
        )

    def activating_features(self, example_scores: np.ndarray) -> np.ndarray:
        return np.flatnonzero(example_scores > self.activating)  # (F,) -> feature indices


def top_examples(feature_scores: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(feature_scores)[::-1][:k]


def decile_pools(
    feature_scores: np.ndarray,
    bound: float,
    rng: np.random.Generator,
    exclude: Sequence[int] = (),
    n_deciles: int = 10,
) -> list[np.ndarray]:
    candidates = np.setdiff1d(np.flatnonzero(feature_scores > bound), exclude)
    weakest_first = candidates[np.argsort(feature_scores[candidates])]
    return [rng.permutation(pool) for pool in np.array_split(weakest_first, n_deciles)]


def inactive_pool(
    feature_scores: np.ndarray, bound: float, rng: np.random.Generator, exclude: Sequence[int] = ()
) -> np.ndarray:
    return rng.permutation(np.setdiff1d(np.flatnonzero(feature_scores <= bound), exclude))
