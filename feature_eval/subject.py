from typing import Protocol, Sequence

import numpy as np
from PIL import Image
import torch


# The model under study, as the evaluation sees it: the dataset images, every feature's activations
# on them and every feature's visualization. A host builds one subject per layer (or per diffusion
# timestep), so examples are 0..N-1 and features are 0..F-1 within it.
class Subject(Protocol):
    def scores(self) -> np.ndarray: ...  # (N, F), for example each activation map's spatial max

    def images(self, indices: Sequence[int]) -> list[Image.Image]: ...  # RGB, in `indices` order

    def activation_maps(self, index: int) -> torch.Tensor: ...  # (F, h, w) of one example

    def visualization(self, feature: int) -> Image.Image: ...
