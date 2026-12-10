from typing import Protocol, Sequence

import numpy as np
from PIL import Image
import torch


class FeatureSource(Protocol):
    """What a host repo provides: a pool of examples, the features' activations on them, and FVs.

    Examples are indexed 0..n_examples-1 and features 0..n_features-1 within one source; a host
    with several layers or diffusion timesteps builds one source per layer or timestep.
    """

    def scores(self) -> np.ndarray:
        """(n_examples, n_features): each example's activation of each feature (e.g. spatial max)."""
        ...

    def images(self, indices: Sequence[int]) -> list[Image.Image]:
        """The examples as RGB images, in the order of `indices`."""
        ...

    def activation_maps(self, index: int) -> torch.Tensor:
        """(n_features, h, w): every feature's spatial activation map on one example."""
        ...

    def visualization(self, feature: int) -> Image.Image:
        """The feature's visualization (FV)."""
        ...
