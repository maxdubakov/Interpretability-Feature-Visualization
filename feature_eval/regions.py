from typing import Sequence

import numpy as np
from PIL import Image, ImageChops, ImageFilter, ImageOps
import torch
import torch.nn.functional as F

CONTOUR_COLOR = (255, 0, 0)


def region(activation_map: torch.Tensor, size: tuple[int, int]) -> np.ndarray:
    """Area above half of the map's own max after bilinear upsampling: (h, w) -> bool (H, W).

    `size` is the image's (width, height), as PIL reports it.
    """
    upsampled = F.interpolate(
        activation_map[None, None].float(), size=size[::-1], mode="bilinear", align_corners=False
    )[0, 0]
    return (upsampled > activation_map.max() / 2).cpu().numpy()


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / (a | b).sum())


def draw_contour(image: Image.Image, mask: np.ndarray, width: int = 3) -> Image.Image:
    pad = width
    mask_image = ImageOps.expand(Image.fromarray(mask.astype(np.uint8) * 255), border=pad, fill=0)
    edge = ImageChops.difference(
        mask_image.filter(ImageFilter.MaxFilter(width)),
        mask_image.filter(ImageFilter.MinFilter(width)),
    )
    edge = edge.crop((pad, pad, pad + image.width, pad + image.height))
    marked = image.copy()
    marked.paste(CONTOUR_COLOR, mask=edge)
    return marked


def pick_decoy(
    maps: torch.Tensor,
    candidates: Sequence[int],
    true_region: np.ndarray,
    size: tuple[int, int],
    rng: np.random.Generator,
    max_iou: float,
) -> tuple[int, np.ndarray, float] | None:
    """A random candidate feature whose region overlaps the true one by at most `max_iou`."""
    for other in rng.permutation(np.asarray(candidates)):
        decoy_region = region(maps[other], size)
        overlap = iou(true_region, decoy_region)
        if overlap <= max_iou:
            return int(other), decoy_region, overlap
    return None
