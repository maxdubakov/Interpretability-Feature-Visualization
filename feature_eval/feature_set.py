from dataclasses import asdict, dataclass
from enum import StrEnum
import json
from pathlib import Path
import shutil
from typing import Literal

import numpy as np

from .regions import draw_contour, pick_decoy, region
from .sampling import ActivationBounds, decile_pools, inactive_pool, top_examples
from .subject import Subject

Task = Literal["detection", "fuzzing"]
TASKS: tuple[Task, ...] = ("detection", "fuzzing")


class ExplanationKind(StrEnum):
    RANDOM_FV = "random_fv"
    FV = "fv"
    EXAMPLES = "examples"
    FV_AND_EXAMPLES = "fv+examples"


# kind -> (the FV file it shows, whether it shows the top dataset examples)
SHOWN: dict[ExplanationKind, tuple[str | None, bool]] = {
    ExplanationKind.RANDOM_FV: ("random_fv.png", False),
    ExplanationKind.FV: ("fv.png", False),
    ExplanationKind.EXAMPLES: (None, True),
    ExplanationKind.FV_AND_EXAMPLES: ("fv.png", True),
}


@dataclass(frozen=True)
class EvalConfig:
    per_decile: int = 10
    n_inactive: int = 100
    n_explanation_examples: int = 5
    max_decoy_iou: float = 0.3
    seed: int = 0


# One test question: one image, asked about under every explanation kind.
@dataclass(frozen=True)
class Item:
    id: str  # "<task>/<n>", the n-th item of its task; judgements refer to items by it
    task: Task
    example: int  # index of the image in the dataset
    image: str  # the test image file, relative to FeatureSet.root
    label: bool  # the correct answer
    decile: int | None  # 0 (weakest) to 9 (strongest); None for a non-activating example
    activation: float  # the example's score for this feature
    marked_feature: int | None = None  # fuzzing only, the feature whose region is drawn
    decoy_iou: float | None = None  # fuzzing decoys only, IoU of the drawn and the true region


@dataclass(frozen=True)
class FeatureSet:
    root: Path
    feature: int
    random_feature: int
    explanation_examples: list[int]
    items: list[Item]

    @classmethod
    def load(cls, root: Path) -> "FeatureSet":
        meta = json.loads((root / "meta.json").read_text())
        with open(root / "items.jsonl") as f:
            items = [Item(**json.loads(line)) for line in f]
        return cls(
            root, meta["feature"], meta["random_feature"], meta["explanation_examples"], items
        )

    def image(self, item: Item) -> Path:
        return self.root / item.image

    def explanation(self, kind: ExplanationKind) -> tuple[Path | None, list[Path]]:
        fv_file, shows_examples = SHOWN[kind]
        explanations = self.root / "explanations"
        fv = explanations / fv_file if fv_file else None
        n_examples = len(self.explanation_examples) if shows_examples else 0
        return fv, [explanations / f"example_{i}.png" for i in range(n_examples)]

    def judgements_path(self, judge_name: str) -> Path:
        return self.root / "judgements" / f"{judge_name}.jsonl"


def build_feature_set(
    subject: Subject,
    feature: int,
    root: Path,
    bounds: ActivationBounds,
    config: EvalConfig = EvalConfig(),
) -> FeatureSet:
    rng = np.random.default_rng([config.seed, feature])
    scores = subject.scores()  # (N, F)
    feature_scores = scores[:, feature]  # (N,)

    shutil.rmtree(root, ignore_errors=True)
    for folder in ("explanations", "detection", "fuzzing"):
        (root / folder).mkdir(parents=True)

    explanation_examples = [
        int(i) for i in top_examples(feature_scores, config.n_explanation_examples)
    ]
    random_feature = int(rng.choice(np.delete(np.arange(scores.shape[1]), feature)))
    subject.visualization(feature).save(root / "explanations" / "fv.png")
    subject.visualization(random_feature).save(root / "explanations" / "random_fv.png")
    for i, image in enumerate(subject.images(explanation_examples)):
        image.save(root / "explanations" / f"example_{i}.png")

    # The examples shown as an explanation never appear as test images.
    pools = decile_pools(feature_scores, bounds.activating[feature], rng, explanation_examples)
    inactive = inactive_pool(feature_scores, bounds.inactive[feature], rng, explanation_examples)
    items = detection_items(subject, feature_scores, pools, inactive, root, config)
    items += fuzzing_items(subject, feature, scores, bounds, pools, rng, root, config)

    meta = {
        "feature": feature,
        "random_feature": random_feature,
        "explanation_examples": explanation_examples,
        "config": asdict(config),
    }
    (root / "meta.json").write_text(json.dumps(meta, indent=2))
    with open(root / "items.jsonl", "w") as f:
        f.writelines(json.dumps(asdict(item)) + "\n" for item in items)
    return FeatureSet.load(root)


def detection_items(
    subject: Subject,
    feature_scores: np.ndarray,
    pools: list[np.ndarray],
    inactive: np.ndarray,
    root: Path,
    config: EvalConfig,
) -> list[Item]:
    chosen = [(int(i), d) for d, pool in enumerate(pools) for i in pool[: config.per_decile]]
    chosen += [(int(i), None) for i in inactive[: config.n_inactive]]
    images = subject.images([example for example, _ in chosen])

    items = []
    for n, ((example, decile), image) in enumerate(zip(chosen, images)):
        path = f"detection/{n:03d}.png"
        image.save(root / path)
        items.append(
            Item(
                id=f"detection/{n:03d}",
                task="detection",
                example=example,
                image=path,
                label=decile is not None,
                decile=decile,
                activation=float(feature_scores[example]),
            )
        )
    return items


def fuzzing_items(
    subject: Subject,
    feature: int,
    scores: np.ndarray,
    bounds: ActivationBounds,
    pools: list[np.ndarray],
    rng: np.random.Generator,
    root: Path,
    config: EvalConfig,
) -> list[Item]:
    pools = [pool[: 3 * config.per_decile] for pool in pools]  # spares for examples with no decoy
    flat = [int(i) for pool in pools for i in pool]
    images = dict(zip(flat, subject.images(flat)))

    def mark(example: int, is_true: bool) -> tuple[int, np.ndarray, float | None] | None:
        maps = subject.activation_maps(example)  # (F, h, w)
        size = images[example].size
        true_region = region(maps[feature], size)
        if is_true:
            return feature, true_region, None
        others = bounds.activating_features(scores[example])
        others = others[others != feature]
        return pick_decoy(maps, others, true_region, size, rng, config.max_decoy_iou)

    items: list[Item] = []
    for decile, pool in enumerate(pools):
        n_true = config.per_decile // 2
        slots = rng.permutation([True] * n_true + [False] * (config.per_decile - n_true))
        # One iterator for all of the decile's slots, so no example is used twice.
        candidates = iter(pool.tolist())
        for is_true in slots:
            for example in candidates:
                marked = mark(example, bool(is_true))
                if marked is not None:
                    break
            else:
                raise ValueError(f"decile {decile} of feature {feature} ran out of examples")
            marked_feature, marked_region, decoy_iou = marked

            n = len(items)
            path = f"fuzzing/{n:03d}.png"
            draw_contour(images[example], marked_region).save(root / path)
            items.append(
                Item(
                    id=f"fuzzing/{n:03d}",
                    task="fuzzing",
                    example=example,
                    image=path,
                    label=bool(is_true),
                    decile=decile,
                    activation=float(scores[example, feature]),
                    marked_feature=marked_feature,
                    decoy_iou=decoy_iou,
                )
            )
    return items
