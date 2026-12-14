import numpy as np
from PIL import Image
import pytest
import torch

from feature_eval.feature_set import EvalConfig, build_feature_set
from feature_eval.sampling import ActivationBounds

CONFIG = EvalConfig(per_decile=2, n_inactive=4, n_explanation_examples=3)


# Each feature's map has a single peak at a random cell, so two features rarely overlap. Example i
# is a plain image whose colour encodes i, and feature f's FV is a plain image coloured by f.
class FakeSubject:
    def __init__(self, n_examples: int = 300, n_features: int = 4, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.maps = torch.zeros(n_examples, n_features, 4, 4)  # (N, F, h, w)
        peaks = rng.integers(0, 4, size=(n_examples, n_features, 2))
        heights = torch.from_numpy(rng.random((n_examples, n_features))).float()
        for n in range(n_examples):
            for f in range(n_features):
                self.maps[n, f, peaks[n, f, 0], peaks[n, f, 1]] = heights[n, f]

    def scores(self) -> np.ndarray:
        return self.maps.amax(dim=(2, 3)).numpy()  # (N, F)

    def images(self, indices):
        return [Image.new("RGB", (16, 16), example_colour(i)) for i in indices]

    def activation_maps(self, index):
        return self.maps[index]

    def visualization(self, feature):
        return Image.new("RGB", (16, 16), (0, 0, 10 * feature))


def example_colour(index: int) -> tuple[int, int, int]:
    return (index % 256, index // 256, 100)


@pytest.fixture
def config() -> EvalConfig:
    return CONFIG


@pytest.fixture
def subject() -> FakeSubject:
    return FakeSubject()


@pytest.fixture
def bounds(subject) -> ActivationBounds:
    return ActivationBounds.from_quantiles(subject.scores(), activating_top=0.5)


@pytest.fixture
def feature_set(subject, bounds, tmp_path):
    return build_feature_set(subject, 1, tmp_path / "1", bounds, CONFIG)
