import io
from functools import cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import snapshot_download
from PIL import Image

from model import VALUE_RANGE

IMAGE_SIZE = 224


@cache
def validation_shards():
    root = snapshot_download('ILSVRC/imagenet-1k', repo_type='dataset',
                             allow_patterns=['data/validation-*.parquet'])
    return sorted(Path(root).glob('data/validation-*.parquet'))


@cache
def shard_offsets():
    return np.cumsum([0] + [pq.ParquetFile(shard).metadata.num_rows for shard in validation_shards()])


def center_crop(image_bytes, size=IMAGE_SIZE):
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    scale = size / min(image.size)
    image = image.resize((max(size, round(image.width * scale)), max(size, round(image.height * scale))),
                         Image.BICUBIC)
    left, top = (image.width - size) // 2, (image.height - size) // 2
    return image.crop((left, top, left + size, top + size))


def to_model_input(images):
    x = torch.from_numpy(np.stack([np.asarray(image) for image in images])).permute(0, 3, 1, 2).float() / 255
    low, high = VALUE_RANGE
    return low + x * (high - low)


def iter_validation(batch_size=128):
    """Yields (indices, crops); an image's index is its row number across all shards in order."""
    offset = 0
    for shard in validation_shards():
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=batch_size, columns=['image']):
            crops = [center_crop(cell['bytes']) for cell in batch.column('image').to_pylist()]
            yield range(offset, offset + len(crops)), crops
            offset += len(crops)


def load_crops(indices):
    offsets = shard_offsets()
    shard_of = np.searchsorted(offsets, indices, side='right') - 1
    crops = {}
    for shard in np.unique(shard_of):
        rows = [i for i, s in zip(indices, shard_of) if s == shard]
        column = pq.read_table(validation_shards()[shard], columns=['image']).column('image')
        taken = column.take([i - offsets[shard] for i in rows]).to_pylist()
        crops.update({i: center_crop(cell['bytes']) for i, cell in zip(rows, taken)})
    return [crops[i] for i in indices]
