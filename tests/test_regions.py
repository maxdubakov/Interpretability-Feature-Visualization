import numpy as np
from PIL import Image
import pytest
import torch

from feature_eval.regions import CONTOUR_COLOR, draw_contour, iou, pick_decoy, region

WHITE = (255, 255, 255)


def test_the_region_is_the_area_above_half_of_the_map_max():
    activation_map = torch.tensor([[1.0, 3.0], [2.0, 0.0]])

    assert region(activation_map, (2, 2)).tolist() == [[False, True], [True, False]]


def test_the_region_is_upsampled_to_the_image_size_given_as_width_and_height():
    activation_map = torch.tensor([[0.0, 4.0]])  # (h=1, w=2)

    mask = region(activation_map, (4, 2))  # bilinear values per row: 0, 1, 3, 4

    assert mask.tolist() == [[False, False, True, True], [False, False, True, True]]


def test_iou_is_the_intersection_over_the_union():
    assert iou(np.array([True, True, False]), np.array([False, True, True])) == pytest.approx(
        1 / 3
    )


def test_the_contour_surrounds_the_region_and_leaves_the_rest_of_the_image():
    mask = np.zeros((9, 9), dtype=bool)
    mask[3:6, 3:6] = True

    marked = draw_contour(Image.new("RGB", (9, 9), WHITE), mask)

    assert marked.getpixel((2, 2)) == CONTOUR_COLOR
    assert marked.getpixel((4, 4)) == WHITE
    assert marked.getpixel((0, 0)) == WHITE


def test_a_region_touching_the_image_border_gets_a_contour_along_that_border():
    mask = np.zeros((9, 9), dtype=bool)
    mask[:, :4] = True

    marked = draw_contour(Image.new("RGB", (9, 9), WHITE), mask)

    assert marked.getpixel((0, 4)) == CONTOUR_COLOR
    assert marked.getpixel((8, 4)) == WHITE


def test_a_decoy_is_a_candidate_whose_region_barely_overlaps_the_true_one():
    maps = torch.tensor(
        [
            [[1.0, 0.0], [0.0, 0.0]],  # the feature
            [[1.0, 0.0], [0.0, 0.0]],  # same region
            [[0.0, 0.0], [0.0, 1.0]],  # disjoint region
        ]
    )
    true_region = region(maps[0], (2, 2))
    rng = np.random.default_rng(0)

    feature, decoy_region, overlap = pick_decoy(maps, [1, 2], true_region, (2, 2), rng, 0.3)

    assert (feature, overlap) == (2, 0.0)
    assert decoy_region.tolist() == [[False, False], [False, True]]
    assert pick_decoy(maps, [1], true_region, (2, 2), rng, 0.3) is None
