import os

# MPS lacks avg_pool3d (used by InceptionV1's local response norm); torch reads this only at import
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from contextlib import suppress
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.optim import Adam
from tqdm import tqdm

from imagenet import iter_validation, load_crops, to_model_input
from model import load_inceptionv1
import render
from render import TargetReached
import transformation

CACHE_DIR = Path("eval_cache")


def default_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


# The channels of one post-ReLU Lucid layer such as "mixed4b", on ImageNet validation. Channel c
# is the FV's "mixed4b_pre_relu:c": on an activating image the ReLU changes neither the spatial
# max nor the area above half of it.
class InceptionSubject:
    def __init__(self, layer: str = "mixed4b", device: str | None = None):
        self.layer = layer
        self.device = device or default_device()
        self.cached_scores: np.ndarray | None = None
        self.crops: dict[int, Image.Image] = {}
        self.captured: dict[str, torch.Tensor] = {}
        self.model = load_inceptionv1().to(self.device)

        def stop_at_layer(module, input, output):
            self.captured["maps"] = output
            raise TargetReached

        getattr(self.model, layer).register_forward_hook(stop_at_layer)

    def layer_maps(self, crops: list[Image.Image]) -> torch.Tensor:
        with torch.no_grad(), suppress(TargetReached):
            self.model(to_model_input(crops).to(self.device))
        return self.captured["maps"]  # (B, F, h, w)

    def scores(self) -> np.ndarray:
        if self.cached_scores is None:
            path = CACHE_DIR / f"{self.layer}_scores.npy"
            if not path.exists():
                batches = tqdm(iter_validation(), desc=f"scoring {self.layer}", total=391)
                maxima = [self.layer_maps(crops).amax(dim=(2, 3)) for _, crops in batches]
                path.parent.mkdir(exist_ok=True)
                np.save(path, torch.cat(maxima).cpu().numpy())  # (N, F)
            self.cached_scores = np.load(path)
        return self.cached_scores

    def images(self, indices: list[int]) -> list[Image.Image]:
        missing = [i for i in indices if i not in self.crops]
        self.crops.update(zip(missing, load_crops(missing)))
        return [self.crops[i] for i in indices]

    def activation_maps(self, index: int) -> torch.Tensor:
        return self.layer_maps(self.images([index]))[0]  # (F, h, w)

    # Rendered with the recipe of new.ipynb: FFT, decorrelated colour, transformation robustness.
    def visualization(self, feature: int, size: int = 128, steps: int = 512) -> Image.Image:
        path = CACHE_DIR / "fv" / f"{self.layer}_{feature}.png"
        if not path.exists():
            image = render.ParameterizedImage(size, fft=True, decorrelate=True, sd=0.01)
            transforms = transformation.TransformationRobustness(
                [
                    transformation.pad_image(),
                    transformation.jitter(16),
                    transformation.random_scale([1.1 ** (n / 10.0) for n in range(-10, 11)]),
                    transformation.random_rotate(range(-5, 6)),
                    transformation.jitter(8),
                    transformation.crop_padding(),
                ]
            )
            images, _ = render.render_vis(
                f"{self.layer}_pre_relu:{feature}",
                Adam(image.parameters(), lr=0.05),
                image,
                transformations=transforms,
                thresholds=[steps],
            )
            pixels = (images[-1].transpose(1, 2, 0) * 255).astype(
                np.uint8
            )  # (3, H, W) -> (H, W, 3)
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels).save(path)
        return Image.open(path).convert("RGB")
