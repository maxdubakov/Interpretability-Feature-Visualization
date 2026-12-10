from functools import cache
import io
from pathlib import Path

from huggingface_hub import snapshot_download
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch

from model import VALUE_RANGE

IMAGE_SIZE = 224


@cache
def validation_shards() -> list[Path]:
    root = snapshot_download(
        "ILSVRC/imagenet-1k", repo_type="dataset", allow_patterns=["data/validation-*.parquet"]
    )
    return sorted(Path(root).glob("data/validation-*.parquet"))


@cache
def shard_offsets() -> np.ndarray:
    rows = [pq.ParquetFile(shard).metadata.num_rows for shard in validation_shards()]
    return np.cumsum([0] + rows)  # (shards + 1,), the first image index of each shard


def center_crop(image_bytes: bytes, size: int = IMAGE_SIZE) -> Image.Image:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    scale = size / min(image.size)
    width = max(size, round(image.width * scale))
    height = max(size, round(image.height * scale))
    image = image.resize((width, height), Image.BICUBIC)
    left, top = (image.width - size) // 2, (image.height - size) // 2
    return image.crop((left, top, left + size, top + size))


def to_model_input(images: list[Image.Image]) -> torch.Tensor:
    pixels = np.stack([np.asarray(image) for image in images])  # (B, H, W, 3), uint8
    x = torch.from_numpy(pixels).permute(0, 3, 1, 2).float() / 255  # (B, 3, H, W) in [0, 1]
    low, high = VALUE_RANGE
    return low + x * (high - low)


# An image's index is its row number across all shards, in order.
def iter_validation(batch_size: int = 128):
    offset = 0
    for shard in validation_shards():
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=batch_size, columns=["image"]):
            crops = [center_crop(cell["bytes"]) for cell in batch.column("image").to_pylist()]
            yield range(offset, offset + len(crops)), crops
            offset += len(crops)


def load_crops(indices: list[int]) -> list[Image.Image]:
    offsets = shard_offsets()
    shard_of = np.searchsorted(offsets, indices, side="right") - 1
    crops = {}
    for shard in np.unique(shard_of):
        rows = [i for i, s in zip(indices, shard_of) if s == shard]
        column = pq.read_table(validation_shards()[shard], columns=["image"]).column("image")
        taken = column.take([i - offsets[shard] for i in rows]).to_pylist()
        crops.update({i: center_crop(cell["bytes"]) for i, cell in zip(rows, taken)})
    return [crops[i] for i in indices]
