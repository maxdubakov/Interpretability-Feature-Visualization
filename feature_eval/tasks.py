from dataclasses import asdict, dataclass
from enum import StrEnum
import json
from pathlib import Path
import shutil
from typing import Literal

import numpy as np

from .regions import draw_contour, pick_decoy, region
from .sampling import ActivationBounds, decile_pools, inactive_pool, top_examples
from .source import FeatureSource

Task = Literal["detection", "fuzzing"]
TASKS: tuple[Task, ...] = ("detection", "fuzzing")


class ExplanationKind(StrEnum):
    RANDOM_FV = "random_fv"
    FV = "fv"
    EXAMPLES = "examples"
    FV_AND_EXAMPLES = "fv+examples"


@dataclass(frozen=True)
class EvalConfig:
    per_decile: int = 10
    n_inactive: int = 100
    n_explanation_examples: int = 5
    max_decoy_iou: float = 0.3
    seed: int = 0


@dataclass(frozen=True)
class Item:
    """One yes/no question for the judge. `label` is the correct answer."""

    id: str
    task: Task
    example: int
    image: str
    label: bool
    decile: int | None
    activation: float
    marked_feature: int | None = None
    decoy_iou: float | None = None


@dataclass(frozen=True)
class FeatureSet:
    """A feature's evaluation folder: explanation images, items, and judgements per judge."""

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
        """The FV (if the kind has one) and the dataset example images (if any) the judge sees."""
        explanations = self.root / "explanations"
        fv = {
            ExplanationKind.RANDOM_FV: explanations / "random_fv.png",
            ExplanationKind.FV: explanations / "fv.png",
            ExplanationKind.FV_AND_EXAMPLES: explanations / "fv.png",
        }.get(kind)
        examples = (
            [explanations / f"example_{i}.png" for i in range(len(self.explanation_examples))]
            if kind in (ExplanationKind.EXAMPLES, ExplanationKind.FV_AND_EXAMPLES)
            else []
        )
        return fv, examples

    def judgements_path(self, judge_name: str) -> Path:
        return self.root / "judgements" / f"{judge_name}.jsonl"


def build_feature_set(
    source: FeatureSource,
    feature: int,
    root: Path,
    bounds: ActivationBounds,
    config: EvalConfig = EvalConfig(),
) -> FeatureSet:
    """Writes the feature's explanations and detection/fuzzing items to `root`, replacing it.

    The top dataset examples shown as an explanation are excluded from the items. Detection and
    fuzzing draw their activating examples from the same shuffled decile pools, so they share
    examples except where fuzzing skips an image that has no valid decoy.
    """
    rng = np.random.default_rng([config.seed, feature])
    scores = source.scores()
    feature_scores = scores[:, feature]

    shutil.rmtree(root, ignore_errors=True)
    for folder in ("explanations", "detection", "fuzzing"):
        (root / folder).mkdir(parents=True)

    explanation_examples = [
        int(i) for i in top_examples(feature_scores, config.n_explanation_examples)
    ]
    random_feature = int(rng.choice(np.delete(np.arange(scores.shape[1]), feature)))
    source.visualization(feature).save(root / "explanations" / "fv.png")
    source.visualization(random_feature).save(root / "explanations" / "random_fv.png")
    for i, image in enumerate(source.images(explanation_examples)):
        image.save(root / "explanations" / f"example_{i}.png")

    pools = decile_pools(feature_scores, bounds.activating[feature], rng, explanation_examples)
    inactive = inactive_pool(feature_scores, bounds.inactive[feature], rng, explanation_examples)
    items = _detection_items(source, feature_scores, pools, inactive, root, config)
    items += _fuzzing_items(source, feature, scores, bounds, pools, rng, root, config)

    (root / "meta.json").write_text(
        json.dumps(
            {
                "feature": feature,
                "random_feature": random_feature,
                "explanation_examples": explanation_examples,
                "config": asdict(config),
            },
            indent=2,
        )
    )
    with open(root / "items.jsonl", "w") as f:
        f.writelines(json.dumps(asdict(item)) + "\n" for item in items)
    return FeatureSet.load(root)


def _detection_items(
    source: FeatureSource,
    feature_scores: np.ndarray,
    pools: list[np.ndarray],
    inactive: np.ndarray,
    root: Path,
    config: EvalConfig,
) -> list[Item]:
    chosen = [(int(i), d) for d, pool in enumerate(pools) for i in pool[: config.per_decile]]
    chosen += [(int(i), None) for i in inactive[: config.n_inactive]]

    items = []
    for n, ((example, decile), image) in enumerate(
        zip(chosen, source.images([example for example, _ in chosen]))
    ):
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


def _fuzzing_items(
    source: FeatureSource,
    feature: int,
    scores: np.ndarray,
    bounds: ActivationBounds,
    pools: list[np.ndarray],
    rng: np.random.Generator,
    root: Path,
    config: EvalConfig,
) -> list[Item]:
    """Half of each decile is marked with the feature's region, half with a decoy's.

    A decoy is another feature that this example also activates, with a region overlapping the
    true one by at most `max_decoy_iou`. Pools hold spare examples for when no decoy qualifies.
    """
    pools = [pool[: 3 * config.per_decile] for pool in pools]
    flat = [int(i) for pool in pools for i in pool]
    images = dict(zip(flat, source.images(flat)))

    items: list[Item] = []
    for decile, pool in enumerate(pools):
        n_true = config.per_decile // 2
        want_true = rng.permutation([True] * n_true + [False] * (config.per_decile - n_true))
        candidates = iter(pool)
        for is_true in want_true:
            while True:
                example = int(next(candidates))
                image = images[example]
                maps = source.activation_maps(example)
                true_region = region(maps[feature], image.size)
                if is_true:
                    marked_feature, marked_region, decoy_iou = feature, true_region, None
                    break
                others = bounds.activating_features(scores[example])
                decoy = pick_decoy(
                    maps,
                    others[others != feature],
                    true_region,
                    image.size,
                    rng,
                    config.max_decoy_iou,
                )
                if decoy is not None:
                    marked_feature, marked_region, decoy_iou = decoy
                    break

            path = f"fuzzing/{len(items):03d}.png"
            draw_contour(image, marked_region).save(root / path)
            items.append(
                Item(
                    id=f"fuzzing/{len(items):03d}",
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
