from pathlib import Path

import pytest

from feature_eval.feature_set import ExplanationKind, FeatureSet, Item
from feature_eval.prompts import Picture, Text, build_prompt, parse_answer

ITEM = Item(
    id="fuzzing/000",
    task="fuzzing",
    example=42,
    image="fuzzing/000.png",
    label=True,
    decile=9,
    activation=3.5,
    marked_feature=1,
)
FEATURE_SET = FeatureSet(Path("set"), 1, 2, [7, 8], [ITEM])


@pytest.mark.parametrize(
    ("answer", "prediction"),
    [
        ("Yes.", True),
        ("no", False),
        ("NO", False),
        ("Yes at first sight, but on reflection, no.", False),
        ("I don't know", None),
        ("", None),
    ],
)
def test_the_last_yes_or_no_in_the_answer_is_the_prediction(answer, prediction):
    assert parse_answer(answer) == prediction


def test_the_prompt_shows_the_explanation_then_the_test_image_then_the_question():
    parts = build_prompt(FEATURE_SET, ITEM, ExplanationKind.FV_AND_EXAMPLES)

    assert [part.path for part in parts if isinstance(part, Picture)] == [
        Path("set/explanations/fv.png"),
        Path("set/explanations/example_0.png"),
        Path("set/explanations/example_1.png"),
        Path("set/fuzzing/000.png"),
    ]
    assert parts[-1].text.startswith("The red contour on the test image marks a region.")
    assert parts[-1].text.endswith("Answer yes or no.")


def test_a_random_fv_is_introduced_with_the_same_words_as_the_real_one():
    random_fv = build_prompt(FEATURE_SET, ITEM, ExplanationKind.RANDOM_FV)
    fv = build_prompt(FEATURE_SET, ITEM, ExplanationKind.FV)

    assert [p for p in random_fv if isinstance(p, Text)] == [p for p in fv if isinstance(p, Text)]
    assert random_fv[2] == Picture(Path("set/explanations/random_fv.png"))
    assert fv[2] == Picture(Path("set/explanations/fv.png"))
