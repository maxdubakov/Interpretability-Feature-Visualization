import os

# MPS lacks avg_pool3d (used by InceptionV1's local response norm); torch reads this only at import
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

from contextlib import suppress
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.optim import Adam
from tqdm import tqdm

import render
import transformation
from imagenet import iter_validation, load_crops, to_model_input
from model import load_inceptionv1
from render import TargetReached

CACHE_DIR = Path('eval_cache')


def default_device():
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


class InceptionSource:
    """feature_eval.FeatureSource over the channels of one InceptionV1 layer, on ImageNet validation.

    `layer` is a post-ReLU Lucid layer such as 'mixed4b'. Its channel indices match the FV's
    'mixed4b_pre_relu:<c>', and on an activating image the ReLU changes neither the spatial max
    nor the area above half of it.
    """

    def __init__(self, layer='mixed4b', device=None):
        self.layer = layer
        self.device = device or default_device()
        self._scores = None
        self._crops = {}

        model = load_inceptionv1().to(self.device)
        self._captured = {}

        def hook(module, input, output):
            self._captured['maps'] = output
            raise TargetReached

        getattr(model, layer).register_forward_hook(hook)
        self._model = model

    def layer_maps(self, crops):
        with torch.no_grad(), suppress(TargetReached):
            self._model(to_model_input(crops).to(self.device))
        return self._captured['maps']

    def scores(self):
        if self._scores is None:
            path = CACHE_DIR / f'{self.layer}_scores.npy'
            if not path.exists():
                batches = tqdm(iter_validation(), desc=f'scoring {self.layer}', total=50_000 // 128 + 1)
                scores = np.concatenate([self.layer_maps(crops).amax(dim=(2, 3)).cpu().numpy()
                                         for _, crops in batches])
                path.parent.mkdir(exist_ok=True)
                np.save(path, scores)
            self._scores = np.load(path)
        return self._scores

    def images(self, indices):
        missing = [i for i in indices if i not in self._crops]
        self._crops.update(zip(missing, load_crops(missing)))
        return [self._crops[i] for i in indices]

    def activation_maps(self, index):
        return self.layer_maps(self.images([index]))[0]

    def visualization(self, feature, size=128, steps=512):
        """Rendered with the recipe of new.ipynb (FFT, decorrelated colour, transformation robustness)."""
        path = CACHE_DIR / 'fv' / f'{self.layer}_{feature}.png'
        if not path.exists():
            image = render.ParameterizedImage(size, fft=True, decorrelate=True, sd=0.01)
            transforms = transformation.TransformationRobustness([
                transformation.pad_image(),
                transformation.jitter(16),
                transformation.random_scale([1.1 ** (n / 10.) for n in range(-10, 11)]),
                transformation.random_rotate(range(-5, 6)),
                transformation.jitter(8),
                transformation.crop_padding(),
            ])
            images, _ = render.render_vis(f'{self.layer}_pre_relu:{feature}', Adam(image.parameters(), lr=0.05),
                                          image, transformations=transforms, thresholds=[steps])
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray((images[-1].transpose(1, 2, 0) * 255).astype(np.uint8)).save(path)
        return Image.open(path).convert('RGB')
