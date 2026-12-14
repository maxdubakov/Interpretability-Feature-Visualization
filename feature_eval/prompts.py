from dataclasses import dataclass
from pathlib import Path
import re

from .feature_set import ExplanationKind, FeatureSet, Item, Task

# Later, I want to conduct an experiment with reasoning included, since model thinks in tokens, too
# we should let it think for as much as it needs to, and then, when it's ready, simply ask to call a tool "answer" with yes or no as a string
SYSTEM_PROMPT = (
    "You are a judge in an interpretability experiment on an image model. You are shown an "
    "explanation of one feature of the model and a test image, and you answer a question about "
    "them with exactly one word: yes or no."
)

QUESTIONS: dict[Task, str] = {
    "detection": "Does the feature activate on the test image?",
    "fuzzing": (
        "The red contour on the test image marks a region. "
        "Is it the region where the feature activates?"
    ),
}


@dataclass(frozen=True)
class Text:
    text: str


@dataclass(frozen=True)
class Picture:
    path: Path


Part = Text | Picture


# A random FV is introduced with the same words as the real one, so the judge cannot tell them
# apart.
def explanation_parts(fv: Path | None, examples: list[Path]) -> list[Part]:
    parts: list[Part] = [Text("Explanation of the feature.")]
    if fv is not None:
        parts += [
            Text(
                "Feature visualization, a synthetic image optimized to activate the feature as "
                "strongly as possible:"
            ),
            Picture(fv),
        ]
    if examples:
        parts += [
            Text(f"The {len(examples)} dataset images that activate the feature most strongly:"),
            *(Picture(path) for path in examples),
        ]
    return parts


def build_prompt(feature_set: FeatureSet, item: Item, kind: ExplanationKind) -> list[Part]:
    return [
        *explanation_parts(*feature_set.explanation(kind)),
        Text("Test image:"),
        Picture(feature_set.image(item)),
        Text(f"{QUESTIONS[item.task]} Answer yes or no."),
    ]


def parse_answer(text: str) -> bool | None:
    words = re.findall(r"\b(yes|no)\b", text.lower())
    return words[-1] == "yes" if words else None  # the last one, in case the judge reasons first
