import numpy as np
from PIL import Image

from feature_eval.feature_set import ExplanationKind, FeatureSet, build_feature_set
from feature_eval.regions import CONTOUR_COLOR


def test_detection_asks_about_each_decile_and_about_non_activating_examples(
    feature_set, bounds, subject
):
    detection = [item for item in feature_set.items if item.task == "detection"]
    feature_scores = subject.scores()[:, 1]

    assert [item.decile for item in detection] == [d for d in range(10) for _ in range(2)] + [
        None
    ] * 4
    assert [item.label for item in detection] == [True] * 20 + [False] * 4
    assert all(feature_scores[item.example] > bounds.activating[1] for item in detection[:20])
    assert all(feature_scores[item.example] <= bounds.inactive[1] for item in detection[20:])
    by_decile = [[item.activation for item in detection if item.decile == d] for d in range(10)]
    assert all(max(weaker) <= min(stronger) for weaker, stronger in zip(by_decile, by_decile[1:]))


def test_fuzzing_marks_half_of_each_decile_with_the_feature_and_half_with_a_decoy(
    feature_set, bounds, subject, config
):
    fuzzing = [item for item in feature_set.items if item.task == "fuzzing"]
    scores = subject.scores()

    assert [item.decile for item in fuzzing] == [d for d in range(10) for _ in range(2)]
    assert len({item.example for item in fuzzing}) == 20
    assert [sorted([a.label, b.label]) for a, b in zip(fuzzing[::2], fuzzing[1::2])] == [
        [False, True]
    ] * 10
    for item in fuzzing:
        if item.label:
            assert (item.marked_feature, item.decoy_iou) == (1, None)
        else:
            assert item.marked_feature != 1
            assert item.decoy_iou <= config.max_decoy_iou
            assert (
                scores[item.example, item.marked_feature] > bounds.activating[item.marked_feature]
            )


def test_the_top_examples_explain_the_feature_and_are_never_test_images(feature_set, subject):
    def colour(example):
        return subject.images([example])[0].getpixel((0, 0))

    top_3 = np.argsort(subject.scores()[:, 1])[::-1][:3].tolist()

    assert feature_set.explanation_examples == top_3
    assert not set(top_3) & {item.example for item in feature_set.items}
    for i, example in enumerate(top_3):
        explanation_image = Image.open(feature_set.root / "explanations" / f"example_{i}.png")
        assert explanation_image.getpixel((0, 0)) == colour(example)


def test_the_fvs_are_the_feature_and_a_random_other_feature(feature_set):
    fv = Image.open(feature_set.root / "explanations" / "fv.png")
    random_fv = Image.open(feature_set.root / "explanations" / "random_fv.png")

    assert feature_set.random_feature != 1
    assert fv.getpixel((0, 0)) == (0, 0, 10)
    assert random_fv.getpixel((0, 0)) == (0, 0, 10 * feature_set.random_feature)


def test_each_test_image_shows_its_example_and_fuzzing_images_add_a_contour(feature_set, subject):
    for item in feature_set.items:
        colours = {colour for _, colour in Image.open(feature_set.image(item)).getcolors()}
        example_colour = subject.images([item.example])[0].getpixel((0, 0))
        if item.task == "detection":
            assert colours == {example_colour}
        else:
            assert colours == {example_colour, CONTOUR_COLOR}


def test_each_explanation_kind_shows_its_fv_and_the_top_examples(feature_set):
    explanations = feature_set.root / "explanations"
    examples = [explanations / f"example_{i}.png" for i in range(3)]

    assert feature_set.explanation(ExplanationKind.RANDOM_FV) == (
        explanations / "random_fv.png",
        [],
    )
    assert feature_set.explanation(ExplanationKind.FV) == (explanations / "fv.png", [])
    assert feature_set.explanation(ExplanationKind.EXAMPLES) == (None, examples)
    assert feature_set.explanation(ExplanationKind.FV_AND_EXAMPLES) == (
        explanations / "fv.png",
        examples,
    )


def test_building_again_gives_the_same_items_and_loading_reads_them_back(
    feature_set, subject, bounds, config, tmp_path
):
    again = build_feature_set(subject, 1, tmp_path / "again", bounds, config)

    assert again.items == feature_set.items
    assert FeatureSet.load(feature_set.root) == feature_set
