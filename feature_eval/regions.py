from typing import Sequence

import numpy as np
from PIL import Image, ImageChops, ImageFilter, ImageOps
import torch
import torch.nn.functional as F

CONTOUR_COLOR = (255, 0, 0)  # red


def region(activation_map: torch.Tensor, size: tuple[int, int]) -> np.ndarray:
    upsampled = F.interpolate(
        activation_map[None, None].float(),  # (h, w) -> (1, 1, h, w), as interpolate expects
        size=size[::-1],  # PIL's (W, H) -> torch's (H, W)
        mode="bilinear",
        align_corners=False,
    )[0, 0]  # (H, W)
    return (upsampled > activation_map.max() / 2).cpu().numpy()  # (H, W), bool


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / (a | b).sum())


def draw_contour(image: Image.Image, mask: np.ndarray, width: int = 3) -> Image.Image:
    # The padding gives a region that touches the image border a contour along that border.
    mask_image = ImageOps.expand(Image.fromarray(mask.astype(np.uint8) * 255), border=width)
    edge = ImageChops.difference(
        mask_image.filter(ImageFilter.MaxFilter(width)),
        mask_image.filter(ImageFilter.MinFilter(width)),
    )
    edge = edge.crop((width, width, width + image.width, width + image.height))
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
    # maps & candidates must be aligned to produce feature contour from feature we choose
    for candidate in rng.permutation(np.asarray(candidates)):
        decoy_region = region(maps[candidate], size)
        overlap = iou(true_region, decoy_region)
        if overlap <= max_iou:
            return int(candidate), decoy_region, overlap
    return None
